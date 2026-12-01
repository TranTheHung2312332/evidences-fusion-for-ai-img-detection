"""Forensic + Provenance (F+P) MLP fusion baseline."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.common import (
    atomic_torch_save,
    display_table,
    get_device,
    resolve_data_dir,
    resolve_experiments_dir,
    resolve_root,
    resolve_weight_dir,
    seed_all,
    write_json,
)
from src.metrics import breakdown_report, metrics_for
from src.provenance import (
    GENERATORS,
    IMAGE_COLUMNS,
    SCENARIOS,
    build_epoch,
    effective_to_text,
    natural_to_effective,
    pool_provenance,
    tokenize_provenance,
)
from spai_utils import (
    F_DIM,
    SPAI_DEFAULT_REVISION,
    decode_image,
    infer_spai_image,
    load_spai_model,
)

EPOCHS = 12
EVAL_STEPS = 100
SAVE_STEPS = 100
PATIENCE = 5
BATCH_SIZE = 32
CHUNK_PAIRS = 32
PATCH_BATCH_SIZE = 8
LR = 1e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval/infer F+P fusion baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval", "infer"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--image", type=Path, default=None, help="Image path when --mode infer.")
    parser.add_argument("--work-dir", type=Path, default=None)
    return parser.parse_args()


class PClassifier(nn.Module):
    def __init__(self, p_run: dict):
        super().__init__()
        config = AutoConfig.from_pretrained(p_run["model"], revision=p_run.get("model_revision"))
        self.encoder = AutoModel.from_config(config).float()
        dim = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def embed(self, tokens):
        return pool_provenance(self.encoder, tokens)

    def forward(self, tokens):
        return self.head(self.embed(tokens)).squeeze(-1)


class Fusion(nn.Module):
    def __init__(self, p_dim: int, f_dim: int = F_DIM):
        super().__init__()
        self.f_proj = nn.Sequential(nn.LayerNorm(f_dim), nn.Linear(f_dim, 128), nn.GELU())
        self.p_proj = nn.Sequential(nn.LayerNorm(p_dim), nn.Linear(p_dim, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(257, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, f, p, available):
        p_projected = self.p_proj(p) * available[:, None]
        fused = torch.cat((self.f_proj(f), p_projected, available[:, None]), dim=1)
        return self.head(fused).squeeze(1)


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    expt_dir = resolve_experiments_dir(root)
    work_dir = args.work_dir or (root / ".cache" / "fp_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    out = expt_dir / "fp"
    train_cache = data_dir / "features" / "f" / "train"
    f_features = data_dir / "features" / "f"
    p_weights = weight_dir / "p.pt"
    f_weights = weight_dir / "spai.pth"
    fp_weights = weight_dir / "fp.pt"
    spai_root = work_dir / "spai"

    if args.mode == "train":
        p_run = json.loads((expt_dir / "p" / "run_config.json").read_text(encoding="utf-8"))
        checkpoint = None
        spai_commit = SPAI_DEFAULT_REVISION
    else:
        checkpoint = torch.load(fp_weights, map_location="cpu", weights_only=True)
        p_run = checkpoint["p_run"]
        spai_commit = checkpoint["spai_commit"]

    p_token_budget = p_run.get("provenance_token_budget", 512)
    repo = p_run["train_repo"]
    revision = p_run["train_revision"]
    n_pairs = p_run["pairs"]
    generators = tuple(p_run["generators"])
    image_columns = ("coco_image", *generators)
    seed = p_run["seed"]

    seed_all(seed)
    device = get_device()
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(p_run["model"], revision=p_run.get("model_revision"))
    p_model = PClassifier(p_run).to(device)
    if args.mode == "train":
        p_checkpoint = torch.load(p_weights, map_location="cpu", weights_only=False)
        p_model.load_state_dict(p_checkpoint["model"])
        del p_checkpoint
    else:
        state = checkpoint["p_model"] if "p_model" in checkpoint else torch.load(p_weights, map_location="cpu", weights_only=True)["model"]
        p_model.load_state_dict(state)
        del state
    p_model.eval().requires_grad_(False)
    p_dim = p_model.encoder.config.hidden_size

    @torch.no_grad()
    def encode_p(rows: list[dict]) -> torch.Tensor:
        vectors = torch.zeros(len(rows), p_dim, device=device)
        indices = [i for i, row in enumerate(rows) if row["available"]]
        for start in range(0, len(indices), BATCH_SIZE):
            ids = indices[start : start + BATCH_SIZE]
            tokens = tokenize_provenance(tokenizer, [rows[i]["text"] for i in ids], device)
            vectors[ids] = p_model.embed(tokens)
        return vectors

    def read_split(split: str, mode: str = "controlled") -> list[dict]:
        metadata_path = data_dir / "raw" / "metadata" / f"{split}.csv"
        provenance_path = data_dir / "features" / "p" / f"{split}.jsonl"
        with metadata_path.open(newline="", encoding="utf-8") as file:
            metadata = {r["image_name"]: r for r in csv.DictReader(file)}
        with provenance_path.open(encoding="utf-8") as file:
            provenance = [json.loads(line) for line in file if line.strip()]
        with np.load(f_features / split / "features.npz", allow_pickle=False) as saved:
            names = saved["image_names"].tolist()
            f_vectors = np.concatenate((saved["embeddings"], saved["logits"][:, None]), axis=1)
        lookup = {name: f_vectors[i] for i, name in enumerate(names)}
        rows = []
        for record in provenance:
            name = record["image_name"]
            meta = metadata[name]
            effective = record["effective"] if mode == "controlled" else natural_to_effective(record["natural"])
            text = effective_to_text(effective, tokenizer, p_token_budget)
            rows.append(
                {
                    "image_name": name,
                    "label": int(meta["label"]),
                    "generator": meta["generator"],
                    "source": meta["source"],
                    "scenario": record["assignment"]["scenario"],
                    "available": text is not None,
                    "text": text or "",
                    "f": lookup[name],
                }
            )
        return rows

    @torch.inference_mode()
    def evaluate(model: Fusion, rows: list[dict]):
        model.eval()
        scores = []
        for start in tqdm(range(0, len(rows), BATCH_SIZE * 2), desc="Evaluate", unit="batch"):
            batch = rows[start : start + BATCH_SIZE * 2]
            f = torch.from_numpy(np.stack([r["f"] for r in batch])).to(device)
            p = encode_p(batch)
            available = torch.tensor([r["available"] for r in batch], dtype=torch.float32, device=device)
            scores.extend(torch.sigmoid(model(f, p, available)).cpu().tolist())
        return np.asarray(scores), metrics_for(rows, scores)

    def prepare_train_features() -> np.ndarray:
        from huggingface_hub import snapshot_download
        import pyarrow.parquet as pq

        chunks = train_cache / "chunks"
        chunks.mkdir(parents=True, exist_ok=True)
        starts = range(0, n_pairs, CHUNK_PAIRS)
        chunk_path = lambda start: chunks / f"{start:05d}.npz"
        manifest = {
            "repo": repo,
            "revision": revision,
            "spai_commit": spai_commit,
            "spai_checkpoint_bytes": f_weights.stat().st_size,
            "columns": image_columns,
            "pairs": n_pairs,
            "chunk_pairs": CHUNK_PAIRS,
            "feature_dim": F_DIM,
        }
        write_json(train_cache / "manifest.json", manifest)
        done = {start for start in starts if chunk_path(start).exists()}
        if len(done) != len(starts):
            snapshot = Path(
                snapshot_download(
                    repo_id=repo,
                    repo_type="dataset",
                    revision=revision,
                    allow_patterns=["data/*.parquet"],
                    cache_dir=str(work_dir / "hf_coco_ai"),
                    max_workers=4,
                )
            )
            shards = sorted((snapshot / "data").glob("train-*.parquet"))
            stage = work_dir / "fp_train_stage"
            stage.mkdir(exist_ok=True)
            spai = [None]
            uploads = []

            def upload(local: Path, target: Path):
                temporary = target.with_suffix(".tmp")
                shutil.copyfile(local, temporary)
                os.replace(temporary, target)
                local.unlink()

            with ThreadPoolExecutor(max_workers=1) as pool, tqdm(
                total=n_pairs * 7,
                initial=sum(min(CHUNK_PAIRS, n_pairs - start) * 7 for start in done),
                desc="Cache F train",
                unit="image",
            ) as bar:
                buffer, cursor = [], 0

                def process(rows, start):
                    if start in done:
                        return
                    if spai[0] is None:
                        spai[0] = load_spai_model(spai_root, f_weights, out, device, revision=spai_commit)
                    model_spai, cfg_spai, cap_spai = spai[0]
                    features = np.empty((len(rows), 7, F_DIM), dtype=np.float32)
                    for i, row in enumerate(rows):
                        for j, column in enumerate(image_columns):
                            blob = row[column]["bytes"]
                            with Image.open(io.BytesIO(blob)) as image:
                                logit, emb, _ = infer_spai_image(
                                    image, model_spai, cfg_spai, cap_spai, device, patch_batch_size=PATCH_BATCH_SIZE
                                )
                            features[i, j] = np.concatenate((emb, np.array([logit], dtype=np.float32)))
                            bar.update(1)
                    local = stage / f"{start:05d}.npz"
                    with local.open("wb") as file:
                        np.savez(file, pair_ids=np.arange(start, start + len(rows)), features=features)
                    uploads.append(pool.submit(upload, local, chunk_path(start)))
                    for task in uploads:
                        if task.done():
                            task.result()

                for shard in shards:
                    for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=list(image_columns)):
                        buffer.extend(batch.to_pylist())
                        while len(buffer) >= CHUNK_PAIRS:
                            process(buffer[:CHUNK_PAIRS], cursor)
                            del buffer[:CHUNK_PAIRS]
                            cursor += CHUNK_PAIRS
                if buffer:
                    process(buffer, cursor)
                for task in uploads:
                    task.result()
            del spai
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"F train: {n_pairs * 7} images, {len(starts)} chunks")
        train_f = np.empty((n_pairs, 7, F_DIM), dtype=np.float32)
        for start in tqdm(starts, desc="Load F train"):
            with np.load(chunk_path(start), allow_pickle=False) as saved:
                train_f[start : start + len(saved["pair_ids"])] = saved["features"]
        return train_f

    if args.mode == "train":
        train_f = prepare_train_features()
        validation = read_split("validation")
        run = {
            "train_repo": repo,
            "train_revision": revision,
            "spai_commit": spai_commit,
            "p_revision": p_run.get("model_revision"),
            "pairs": n_pairs,
            "seed": seed,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "chunk_pairs": CHUNK_PAIRS,
            "patch_batch_size": PATCH_BATCH_SIZE,
            "lr": LR,
            "selection_metric": "validation_accuracy_at_0.5",
            "threshold": 0.5,
            "eval_steps": EVAL_STEPS,
            "save_steps": SAVE_STEPS,
            "early_stopping_patience": PATIENCE,
            "early_stopping_min_delta": 0.0001,
        }
        fusion = Fusion(p_dim).to(device)
        optimizer = torch.optim.AdamW(fusion.parameters(), lr=LR, weight_decay=0.01)
        loss_fn = nn.BCEWithLogitsLoss()

        def train_batch(rows):
            indices = [0 if r["label"] == 0 else 1 + generators.index(r["generator"]) for r in rows]
            f = torch.from_numpy(train_f[[r["pair_id"] for r in rows], indices]).to(device)
            p_rows = []
            for row in rows:
                text = effective_to_text(row["effective"], tokenizer, p_token_budget)
                p_rows.append({"available": text is not None, "text": text or ""})
            p = encode_p(p_rows)
            available = torch.tensor([r["available"] for r in p_rows], dtype=torch.float32, device=device)
            labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32, device=device)
            return f, p, available, labels

        start_epoch = start_batch = step = bad_checks = 0
        total_loss, seen, history, best = 0.0, 0, [], None
        best_accuracy = stopping_accuracy = -1.0
        saved_rng = None
        last = torch.load(fp_weights, map_location="cpu", weights_only=True) if args.resume and fp_weights.exists() else None
        if last is not None:
            state = last["training"]
            fusion.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch, start_batch, step = state["next_epoch"], state["next_batch"], state["step"]
            history = state["history"]
            best_accuracy = state["best_accuracy"]
            stopping_accuracy, bad_checks = -1.0, 0
            for check in history:
                if check["validation_accuracy"] > stopping_accuracy + 0.0001:
                    stopping_accuracy, bad_checks = check["validation_accuracy"], 0
                else:
                    bad_checks += 1
            total_loss, seen, saved_rng = state["total_loss"], state["seen"], state["rng"]
            if last["model"] is not None:
                best = {key: last[key] for key in ("model", "step", "epoch", "validation_accuracy")}
            if state["finished"]:
                fusion.load_state_dict(best["model"])
        write_json(out / "run_config.json", run)

        def snapshot():
            return {key: value.detach().cpu().clone() for key, value in fusion.state_dict().items()}

        def assess(epoch: int) -> bool:
            nonlocal best, best_accuracy, stopping_accuracy, bad_checks, total_loss, seen
            scores, _ = evaluate(fusion, validation)
            report = breakdown_report(validation, scores, "controlled")
            accuracy = float(report["overall"]["accuracy"])
            history.append({"step": step, "epoch": epoch, "loss": total_loss / seen, "validation_accuracy": accuracy, "validation_roc_auc": float(report["overall"]["roc_auc"])})
            write_json(out / "training_history.json", history)
            improved = accuracy > best_accuracy
            if improved:
                best_accuracy = accuracy
                best = {"model": snapshot(), "step": step, "epoch": epoch, "validation_accuracy": accuracy}
                write_json(out / "validation_metrics.json", report)
            if accuracy > stopping_accuracy + 0.0001:
                stopping_accuracy, bad_checks = accuracy, 0
            else:
                bad_checks += 1
            print(f"Step {step}: loss={total_loss / seen:.4f}, val_acc={accuracy:.4f}")
            total_loss, seen = 0.0, 0
            return improved

        def persist(next_epoch: int, next_batch: int, finished: bool):
            selected = best or {"model": None, "step": 0, "epoch": 0, "validation_accuracy": None}
            payload = {
                "p_run": p_run,
                "spai_commit": spai_commit,
                **selected,
                "run_config": run,
                "training": {
                    "model": snapshot(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": torch.amp.GradScaler("cuda", enabled=False).state_dict(),
                    "scheduler": None,
                    "next_epoch": next_epoch,
                    "next_batch": next_batch,
                    "step": step,
                    "history": history,
                    "bad_checks": bad_checks,
                    "best_accuracy": best_accuracy,
                    "stopping_accuracy": stopping_accuracy,
                    "total_loss": total_loss,
                    "seen": seen,
                    "rng": {
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    },
                    "finished": finished,
                },
            }
            atomic_torch_save(payload, fp_weights)

        if not (last is not None and last["training"]["finished"]):
            stop = False
            for epoch in range(start_epoch, EPOCHS):
                torch.manual_seed(seed + epoch)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + epoch)
                rows = build_epoch(epoch, n_pairs=n_pairs, generators=generators, seed=seed)
                order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
                batches = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
                first = start_batch if epoch == start_epoch else 0
                if saved_rng is not None and first:
                    torch.set_rng_state(saved_rng["torch"])
                    if torch.cuda.is_available():
                        torch.cuda.set_rng_state_all(saved_rng["cuda"])
                for index in tqdm(range(first, batches), initial=first, total=batches, desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch"):
                    batch = [rows[i] for i in order[index * BATCH_SIZE : (index + 1) * BATCH_SIZE]]
                    fusion.train()
                    optimizer.zero_grad(set_to_none=True)
                    f_t, p_t, avail_t, labels_t = train_batch(batch)
                    loss = loss_fn(fusion(f_t, p_t, avail_t), labels_t)
                    loss.backward()
                    optimizer.step()
                    step += 1
                    total_loss += float(loss.item()) * len(batch)
                    seen += len(batch)
                    next_epoch, next_batch = (epoch, index + 1) if index + 1 < batches else (epoch + 1, 0)
                    final = next_epoch == EPOCHS and next_batch == 0
                    improved = assess(epoch + 1) if (step % EVAL_STEPS == 0 or final) else False
                    stop = bad_checks >= PATIENCE
                    finished = stop or final
                    if step % SAVE_STEPS == 0 or improved or finished:
                        persist(next_epoch, next_batch, finished)
                    if stop:
                        break
                if stop:
                    break

        checkpoint = torch.load(fp_weights, map_location="cpu", weights_only=True)
        if "f_model" not in checkpoint:
            f_backbone, _, _ = load_spai_model(spai_root, f_weights, out, torch.device("cpu"), revision=spai_commit)
            checkpoint.update(
                {
                    "f_model": f_backbone.state_dict(),
                    "p_model": {key: value.detach().cpu() for key, value in p_model.state_dict().items()},
                }
            )
            atomic_torch_save(checkpoint, fp_weights)
            del f_backbone
        del train_f

    fusion = Fusion(p_dim).to(device)
    fusion.load_state_dict(checkpoint["model"])
    fusion.eval()
    checkpoint_epoch = checkpoint["epoch"]
    checkpoint_step = checkpoint.get("step")

    if args.mode == "infer":
        if args.image is None:
            raise ValueError("--image is required when --mode infer")
        spai_bundle = load_spai_model(spai_root, f_weights, out, device, revision=spai_commit, state_dict=checkpoint.get("f_model"))
        image = decode_image(args.image)
        try:
            logit, emb, _ = infer_spai_image(image, *spai_bundle, device, patch_batch_size=PATCH_BATCH_SIZE)
        finally:
            image.close()
        f_vec = np.concatenate((emb, np.array([logit], dtype=np.float32)))
        with torch.inference_mode():
            score = torch.sigmoid(
                fusion(
                    torch.from_numpy(f_vec[None]).to(device),
                    encode_p([{"available": False, "text": ""}]),
                    torch.tensor([0.0], device=device),
                )
            ).item()
        print(f"{args.image}: p_ai={score:.4f}")
        return

    for split in ("validation", "test"):
        results = {}
        for mode in ("controlled", "raw"):
            rows = read_split(split, mode)
            scores, _ = evaluate(fusion, rows)
            result = breakdown_report(rows, scores, mode)
            if mode == "raw":
                result.pop("by_scenario", None)
            result.update(mode=mode, checkpoint_epoch=checkpoint_epoch, checkpoint_step=checkpoint_step)
            prefix = split if mode == "controlled" else f"{split}_raw"
            write_json(out / f"{prefix}_metrics.json", result)
            keys = ("image_name", "label", "source", "generator", "scenario") if mode == "controlled" else ("image_name", "label", "source", "generator", "available")
            frame = pd.DataFrame([{k: row[k] for k in keys} | {"fp_score": float(score), "fp_pred": int(score >= 0.5)} for row, score in zip(rows, scores)])
            frame.to_csv(out / f"{prefix}_predictions.csv", index=False)
            frame.loc[frame.label.eq(1)].groupby("generator").agg(n=("image_name", "size"), ai_recall=("fp_pred", "mean")).to_csv(out / f"{prefix}_per_generator.csv")
            frame.loc[frame.label.eq(0)].groupby("source").agg(n=("image_name", "size"), false_positive_rate=("fp_pred", "mean")).to_csv(out / f"{prefix}_per_real_source.csv")
            print(f"{split} — {mode}, checkpoint step {checkpoint_step}, epoch {checkpoint_epoch}")
            display_table(pd.Series(result["overall"], name="value").to_frame())
            results[mode] = result


if __name__ == "__main__":
    main()
