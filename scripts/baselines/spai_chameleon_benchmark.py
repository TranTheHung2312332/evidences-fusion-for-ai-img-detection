"""SPAI zero-shot evaluation on the Chameleon benchmark."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import gdown
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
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
from src.spai_utils import SPAI_DEFAULT_REVISION, infer_spai_image, load_spai_model

CHAMELEON_GDRIVE_ID = "1QLYJMhy0CbBVT01BLkkw7KPPL5BpmxnH"
PATCH_BATCH_SIZE = 8
SAVE_EVERY = 25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPAI zero-shot benchmark on Chameleon.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--chameleon-dir", type=Path, default=None)
    parser.add_argument("--chameleon-zip", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    expt_dir = resolve_experiments_dir(root)

    cache_root = data_dir / "features" / "chameleon"
    f_cache = cache_root / "forensic.jsonl"
    out = expt_dir / "spai_chameleon"
    local_root = args.work_dir or (root / ".cache" / "spai_chameleon")
    chameleon_zip = args.chameleon_zip or (local_root / "Chameleon.zip")
    chameleon_dir = args.chameleon_dir or (data_dir / "raw" / "chameleon")
    spai_weights = weight_dir / "spai.pth"
    spai_root = local_root / "spai_repo"

    device = get_device()
    for folder in (cache_root, out, local_root):
        folder.mkdir(parents=True, exist_ok=True)

    def read_cache(path: Path) -> dict:
        records = {}
        sources = ([path] if path.exists() else []) + sorted(path.with_suffix(".parts").glob("*.jsonl"))
        for source in sources:
            data = source.read_bytes()
            if source != path and hashlib.sha256(data).hexdigest() != source.stem.rsplit("-", 1)[-1]:
                continue
            for line in data.splitlines():
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                records[record["image_id"]] = record
        return records

    def append_records(path: Path, records: list[dict]) -> None:
        if not records:
            return
        payload = "".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        name = f"{time.time_ns():020d}-{digest}.jsonl"
        folder = path.with_suffix(".parts")
        folder.mkdir(parents=True, exist_ok=True)
        local = local_root / name
        try:
            with local.open("wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            shutil.copyfile(local, folder / name)
        finally:
            local.unlink(missing_ok=True)

    def dataset_source():
        for candidate in (chameleon_dir, chameleon_dir / "Chameleon/test", chameleon_dir / "test"):
            if (candidate / "0_real").is_dir() and (candidate / "1_fake").is_dir():
                return candidate, None
        if not chameleon_zip.is_file():
            gdown.download(id=CHAMELEON_GDRIVE_ID, output=str(chameleon_zip), quiet=False)
        return None, zipfile.ZipFile(chameleon_zip)

    def read_manifest() -> pd.DataFrame:
        path = cache_root / "manifest.csv"
        if path.exists():
            return pd.read_csv(path, keep_default_na=False)[["image_id", "label"]].sort_values("image_id").reset_index(drop=True)
        src_root, archive = dataset_source()
        if src_root is not None:
            names = [p.relative_to(src_root).as_posix() for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        else:
            with archive:
                names = [
                    p[len("Chameleon/test/") :]
                    for p in archive.namelist()
                    if p.startswith("Chameleon/test/") and Path(p).suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
        labels = {"0_real": 0, "1_fake": 1}
        frame = pd.DataFrame([{"image_id": name, "label": labels[name.split("/")[0]]} for name in sorted(names) if name.split("/")[0] in labels])
        frame.to_csv(path, index=False)
        return frame

    metadata = read_manifest()

    saved = read_cache(f_cache)
    pending = [name for name in metadata.image_id if name not in saved]
    if pending:
        src_root, archive = dataset_source()
        with archive if archive is not None else contextlib.nullcontext():
            model, cfg, captured = load_spai_model(
                spai_root=spai_root,
                weights_path=spai_weights,
                output_dir=local_root / "spai_output",
                device=device,
                revision=SPAI_DEFAULT_REVISION,
            )
            buffer = []
            try:
                for name in tqdm(pending, desc="SPAI / Chameleon", unit="image"):
                    stream_ctx = (src_root / name).open("rb") if src_root is not None else archive.open("Chameleon/test/" + name)
                    with stream_ctx as stream:
                        with Image.open(stream) as image:
                            logit, _, srs = infer_spai_image(image, model, cfg, captured, device, patch_batch_size=PATCH_BATCH_SIZE)
                            buffer.append({"image_id": name, "logit": logit, "srs": srs.tolist()})
                    if len(buffer) >= SAVE_EVERY:
                        append_records(f_cache, buffer)
                        buffer.clear()
            finally:
                append_records(f_cache, buffer)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        saved = read_cache(f_cache)

    predictions = metadata.copy()
    predictions["spai_logit"] = [saved[name]["logit"] for name in predictions.image_id]
    predictions["score"] = torch.sigmoid(torch.tensor(predictions.spai_logit.to_numpy(), dtype=torch.float64)).numpy()
    predictions["prediction"] = predictions.score.gt(0.5).astype(int)

    labels = predictions.label.to_numpy()
    scores = predictions.score.to_numpy()
    predicted = predictions.prediction.to_numpy()
    metrics = {
        "n": len(predictions),
        "n_real": int((labels == 0).sum()),
        "n_fake": int((labels == 1).sum()),
        "accuracy": float(accuracy_score(labels, predicted)),
        "fake_accuracy": float((predicted[labels == 1] == 1).mean()),
        "real_accuracy": float((predicted[labels == 0] == 0).mean()),
        "ap": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "threshold": 0.5,
        "decision": "AI if score > 0.5",
        "model": "SPAI zero-shot",
        "spai_revision": SPAI_DEFAULT_REVISION,
        "weights": str(spai_weights),
        "preprocessing": "RGB_native_resolution_symmetric_zero_pad_minimum_no_resize",
    }
    predictions.to_csv(out / "predictions.csv", index=False)
    write_json(out / "metrics.json", metrics)
    columns = ("accuracy", "fake_accuracy", "real_accuracy", "ap", "roc_auc", "macro_f1")
    summary = pd.DataFrame([{key: 100.0 * metrics[key] for key in columns}])
    summary.to_csv(out / "metrics_percent.csv", index=False)
    display_table(summary.round(2))


if __name__ == "__main__":
    main()
