"""Forensic branch (F): SPAI zero-shot inference and forensic/SRS feature extraction."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm.auto import tqdm

from src.common import (
    display_table,
    get_device,
    resolve_data_dir,
    resolve_experiments_dir,
    resolve_root,
    resolve_weight_dir,
    write_json,
)
from src.forensic_train import (
    COCO_AI_PAIRS,
    COCO_AI_REPO,
    COCO_AI_REVISION,
    prepare_train_forensic_cache,
)
from src.provenance import IMAGE_COLUMNS
from src.spai_utils import (
    SPAI_DEFAULT_REVISION,
    SRS_NAMES,
    decode_image,
    infer_spai_image,
    load_spai_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPAI zero-shot evaluation and F feature caching.")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    parser.add_argument("--weight-dir", type=Path, default=None, help="Directory containing spai.pth.")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--work-dir", type=Path, default=None, help="Local scratch directory for ZIP extraction/staging.")
    parser.add_argument("--spai-root", type=Path, default=None, help="Local directory to clone SPAI repository.")
    parser.add_argument("--download-weights", action="store_true", help="Download SPAI weights via gdown if missing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    expt_dir = resolve_experiments_dir(root)

    split = args.split
    out = expt_dir / "spai_zero_shot" / split
    data_out = data_dir / "features" / "f" / split
    work_dir = args.work_dir or (root / ".cache" / "spai_work")
    spai_root = args.spai_root or (work_dir / "spai_repo")
    weights = weight_dir / "spai.pth"

    out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    if split == "train":
        prepare_train_forensic_cache(
            data_out,
            repo=COCO_AI_REPO,
            revision=COCO_AI_REVISION,
            columns=IMAGE_COLUMNS,
            pairs=COCO_AI_PAIRS,
            weights_path=weights,
            work_dir=work_dir,
            spai_root=spai_root,
            output_dir=out,
            device=get_device(),
            patch_batch_size=args.patch_batch_size,
            download_weights=args.download_weights,
        )
        return

    # Prefer already-extracted images under datasets/raw/<split> or datasets/<split>, else extract ZIP.
    image_root = work_dir / "spai_images" / split
    direct_candidates = [data_dir / "raw" / split, data_dir / split]
    existing_dir = next((p for p in direct_candidates if p.is_dir() and any(p.iterdir())), None)
    if existing_dir is not None:
        image_root = existing_dir
    elif not (image_root / ".extracted").exists():
        zip_source = data_dir / "raw" / f"{split}.zip"
        if not zip_source.is_file():
            raise FileNotFoundError(f"Neither extracted folder nor {zip_source} was found.")
        zip_local = work_dir / f"{split}.zip"
        shutil.copyfile(zip_source, zip_local)
        image_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_local) as archive:
            archive.extractall(image_root)
        zip_local.unlink()
        (image_root / ".extracted").touch()

    metadata = pd.read_csv(data_dir / "raw" / "metadata" / f"{split}.csv", low_memory=False)
    metadata = metadata.loc[metadata["split"].eq(split)].sort_values("image_name").reset_index(drop=True)
    if metadata.empty or metadata["image_name"].duplicated().any() or not metadata["label"].isin([0, 1]).all():
        raise ValueError("Metadata is empty, has duplicate image_name, or invalid labels.")

    image_paths: dict[str, Path] = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.name != ".extracted":
            if path.name in image_paths:
                raise ValueError(f"Duplicate filename in {image_root}: {path.name}")
            image_paths[path.name] = path
    missing = set(metadata["image_name"]) - image_paths.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing images: {sorted(missing)[:3]}")
    print(f"{split}: {len(metadata)} images")

    device = get_device()
    model, cfg, captured = load_spai_model(
        spai_root=spai_root,
        weights_path=weights,
        output_dir=out,
        device=device,
        revision=SPAI_DEFAULT_REVISION,
        download_if_missing=args.download_weights,
    )
    print(f"SPAI {SPAI_DEFAULT_REVISION[:8]} | {device} | embedding={model.norm.normalized_shape[0]}")

    checkpoint = data_out / "checkpoint.npz"
    legacy_checkpoint = out / "checkpoint.npz"
    if not checkpoint.exists() and legacy_checkpoint.exists():
        checkpoint = legacy_checkpoint
    parts = data_out / "checkpoint_parts"
    stage = work_dir / "spai_checkpoint" / split
    parts.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)

    names, logits, embeddings, srs_values = [], [], [], []
    expected = metadata["image_name"].tolist()

    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            names = saved["image_names"].tolist()
            logits = saved["logits"].tolist()
            embeddings = list(saved["embeddings"])
            srs_values = list(saved["srs_summary"])
    for part in sorted(parts.glob("part_*.npz")):
        with np.load(part, allow_pickle=False) as saved:
            if int(part.stem.split("_")[1]) != len(names):
                raise ValueError(f"Non-contiguous checkpoint part: {part}")
            names.extend(saved["image_names"].tolist())
            logits.extend(saved["logits"].tolist())
            embeddings.extend(saved["embeddings"])
            srs_values.extend(saved["srs_summary"])

    if names != expected[: len(names)] or len(set(map(len, (names, logits, embeddings, srs_values)))) != 1:
        raise ValueError("Checkpoint does not match metadata; inspect before resuming.")

    def upload_part(local: Path, remote: Path) -> None:
        temporary = remote.with_suffix(".tmp")
        shutil.copyfile(local, temporary)
        os.replace(temporary, remote)
        local.unlink()

    def save_part(start: int):
        local = stage / f"part_{start:06d}.npz"
        with local.open("wb") as file:
            np.savez(
                file,
                image_names=np.asarray(names[start:]),
                logits=np.asarray(logits[start:], dtype=np.float32),
                embeddings=np.asarray(embeddings[start:], dtype=np.float32),
                srs_summary=np.asarray(srs_values[start:], dtype=np.float32),
            )
        return pool.submit(upload_part, local, parts / local.name)

    pool = ThreadPoolExecutor(max_workers=1)
    uploads = []
    pending_start = len(names)
    try:
        for name in tqdm(expected[len(names) :], initial=len(names), total=len(expected), desc=f"SPAI {split}"):
            try:
                image = decode_image(image_paths[name])
                try:
                    logit, embedding, srs = infer_spai_image(
                        image, model, cfg, captured, device, patch_batch_size=args.patch_batch_size
                    )
                finally:
                    image.close()
            except Exception as exc:
                raise RuntimeError(f"Error processing {name}") from exc
            names.append(name)
            logits.append(logit)
            embeddings.append(embedding)
            srs_values.append(srs)
            if len(names) - pending_start >= args.save_every:
                uploads.append(save_part(pending_start))
                pending_start = len(names)
                for task in uploads:
                    if task.done():
                        task.result()
    finally:
        if pending_start < len(names):
            uploads.append(save_part(pending_start))
        pool.shutdown(wait=True)
        for task in uploads:
            task.result()

    local_features = stage / "features.npz"
    with local_features.open("wb") as file:
        np.savez(
            file,
            image_names=np.asarray(names),
            logits=np.asarray(logits, dtype=np.float32),
            embeddings=np.asarray(embeddings, dtype=np.float32),
            srs_summary=np.asarray(srs_values, dtype=np.float32),
            srs_names=SRS_NAMES,
        )
    shutil.copyfile(local_features, data_out / "features.npz")

    scores = torch.sigmoid(torch.tensor(logits)).numpy()
    predictions = metadata.copy()
    predictions["spai_logit"] = logits
    predictions["spai_score"] = scores
    predictions["spai_pred"] = (scores >= 0.5).astype(int)
    predictions.to_csv(out / "predictions.csv", index=False)
    print(f"Saved {len(names)} images to {out}")

    y = predictions["label"].astype(int)
    pred = predictions["spai_pred"]
    metrics = {
        "n": len(predictions),
        "threshold": 0.5,
        "primary_metric": "accuracy",
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "ai_precision": precision_score(y, pred, zero_division=0),
        "ai_recall": recall_score(y, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
    if y.nunique() == 2:
        metrics["roc_auc"] = roc_auc_score(y, scores)
        metrics["average_precision"] = average_precision_score(y, scores)
    metrics = {key: value.item() if isinstance(value, np.generic) else value for key, value in metrics.items()}
    write_json(out / "metrics.json", metrics)

    ai = predictions.loc[y.eq(1)]
    per_generator = (
        ai.groupby("generator")
        .agg(n=("image_name", "size"), ai_recall=("spai_pred", "mean"), mean_score=("spai_score", "mean"))
        .reset_index()
    )
    per_generator.to_csv(out / "per_generator.csv", index=False)

    real = predictions.loc[y.eq(0)]
    per_source = (
        real.groupby("source")
        .agg(n=("image_name", "size"), false_positive_rate=("spai_pred", "mean"), mean_score=("spai_score", "mean"))
        .reset_index()
    )
    per_source.to_csv(out / "per_real_source.csv", index=False)

    display_table(per_generator)
    display_table(per_source)


if __name__ == "__main__":
    main()
