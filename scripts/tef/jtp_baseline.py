"""Joint Text Attention Pooling (JTP) baseline with frozen ModernBERT-base."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from src.common import get_device, resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir, seed_all
from src.provenance import GENERATORS, effective_to_text, natural_to_effective
from src.tef_common import (
    DEFAULT_INSTRUCTION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    TokenBatchEncoder,
    TokenPooler,
    configure_determinism,
    evaluate_all,
    forensic_text,
    read_semantics,
    read_train_forensic_texts,
    fit_tef,
    restore_model,
)

BASELINE = "jtp"
SEED = 42
EPOCHS = 12
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 0.01
EVAL_STEPS = 100
SAVE_STEPS = 10
PATIENCE = 5
MIN_DELTA = 1e-4
HEAD_DIM = 128
POOL_DIM = 128
P_TOKEN_BUDGET = 512
MAX_LENGTH = 16384
ENCODE_BATCH_SIZE = 1
ATTENTION_QUERY_CHUNK = 128
ENCODE_TOKEN_BUDGET = 16384 * 2
TOKEN_CACHE_MB = 256
N_PAIRS = 10017


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval JTP baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="eval")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def evidence_text(report: str | None, forensic: str, provenance: str | None) -> str:
    semantic = report if report is not None else "Evidence unavailable."
    parts = [f"[SEMANTIC]\n{semantic}", forensic]
    if provenance is not None:
        parts.append(provenance)
    return "\n\n".join(parts)


class PoolTrainingModel(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.pooler = TokenPooler(embed_dim, POOL_DIM)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, HEAD_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HEAD_DIM, 1),
        )

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pooler(hidden, mask)).squeeze(-1)


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    out = resolve_experiments_dir(root) / (f"{BASELINE}_eval" if args.mode == "eval" else BASELINE)
    weights = weight_dir / f"{BASELINE}.pt"
    last_weights = weight_dir / f"{BASELINE}_last.pt"

    seed_all(SEED)
    dtype = configure_determinism("auto")
    device = get_device()

    checkpoint = None
    p_budget = P_TOKEN_BUDGET
    if args.mode == "eval":
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    elif not args.no_resume and last_weights.is_file():
        checkpoint = torch.load(last_weights, map_location="cpu", weights_only=True)
    if checkpoint is not None:
        p_budget = checkpoint["run_config"].get("provenance_token_budget", p_budget)

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID, revision=DEFAULT_MODEL_REVISION, padding_side="right")
    backbone = (
        AutoModel.from_pretrained(
            DEFAULT_MODEL_ID,
            revision=DEFAULT_MODEL_REVISION,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            reference_compile=False,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    embed_dim = backbone.config.hidden_size
    encoder = TokenBatchEncoder(
        backbone,
        tokenizer,
        DEFAULT_INSTRUCTION,
        device,
        dtype,
        max_length=MAX_LENGTH,
        encode_batch_size=ENCODE_BATCH_SIZE,
        encode_token_budget=ENCODE_TOKEN_BUDGET,
        token_cache_mb=TOKEN_CACHE_MB,
        attention_query_chunk=ATTENTION_QUERY_CHUNK,
    )

    def read_split(split: str, mode: str = "controlled") -> list[dict]:
        metadata_path = data_dir / f"raw/metadata/{split}.csv"
        provenance_path = data_dir / f"features/p/{split}.jsonl"
        feature_path = data_dir / f"features/f/{split}/features.npz"
        with metadata_path.open(newline="", encoding="utf-8") as file:
            metadata = {row["image_name"]: row for row in csv.DictReader(file)}
        semantic = read_semantics(data_dir, split)
        with provenance_path.open(encoding="utf-8") as file:
            provenance = [json.loads(line) for line in file if line.strip()]
        with np.load(feature_path, allow_pickle=False) as data:
            names = data["image_names"].tolist()
            forensic = {name: forensic_text(data["logits"][i], data["srs_summary"][i]) for i, name in enumerate(names)}
        rows = []
        for record in sorted(provenance, key=lambda row: row["image_name"]):
            name = record["image_name"]
            meta = metadata[name]
            effective = record["effective"] if mode == "controlled" else natural_to_effective(record["natural"])
            p_text = effective_to_text(effective, tokenizer, p_budget)
            rows.append(
                {
                    "image_name": name,
                    "label": int(meta["label"]),
                    "source": meta["source"],
                    "generator": meta["generator"],
                    "scenario": record["assignment"]["scenario"],
                    "available": p_text is not None,
                    "text": evidence_text(semantic[name], forensic[name], p_text),
                }
            )
        return rows

    train_s = train_f = None
    if args.mode == "train":
        train_s = read_semantics(data_dir, "train")
        train_f = read_train_forensic_texts(data_dir, N_PAIRS)

    validation = read_split("validation", "controlled")

    def backward_image_batch(model, rows, _epoch, scaler):
        texts = []
        for row in rows:
            key = (row["pair_id"], row["generator"] if row["label"] else "coco_image")
            texts.append(evidence_text(train_s.get(key), train_f[key], effective_to_text(row["effective"], tokenizer, p_budget)))
        total_loss = 0.0
        for indices, hidden, mask in encoder.batches(texts):
            labels = torch.tensor([rows[i]["label"] for i in indices], dtype=torch.float32, device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(model(hidden, mask), labels, reduction="sum") / len(rows)
            scaler.scale(loss).backward()
            total_loss += loss.detach().item()
        return total_loss

    @torch.no_grad()
    def predict_rows(model, rows: list[dict], description: str = "Evaluate") -> np.ndarray:
        model.eval()
        scores = np.empty(len(rows), dtype=np.float64)
        for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=description, unit="batch"):
            batch = rows[start : start + BATCH_SIZE]
            for indices, hidden, mask in encoder.batches([row["text"] for row in batch]):
                scores[np.asarray(indices) + start] = torch.sigmoid(model(hidden, mask)).cpu().numpy()
        return scores

    if args.mode == "train":
        run = {
            "baseline": BASELINE,
            "stage": "joint_pooling_and_mlp",
            "model": DEFAULT_MODEL_ID,
            "model_revision": DEFAULT_MODEL_REVISION,
            "instruction": DEFAULT_INSTRUCTION,
            "provenance_token_budget": p_budget,
            "max_length": MAX_LENGTH,
            "backbone_frozen": True,
            "head_dim": HEAD_DIM,
            "pool_dim": POOL_DIM,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "eval_steps": EVAL_STEPS,
            "save_steps": SAVE_STEPS,
            "early_stopping_patience": PATIENCE,
            "early_stopping_min_delta": MIN_DELTA,
            "selection_metric": "validation_controlled_accuracy_at_0.5",
            "threshold": 0.5,
            "pooling": "shared_query_attention_l2",
            "pooler_trainable": True,
        }
        model, checkpoint = fit_tef(
            lambda: PoolTrainingModel(embed_dim),
            backward_image_batch,
            lambda current: predict_rows(current, validation, "Validation"),
            validation,
            run,
            out,
            weights,
            EPOCHS,
            device=device,
            dtype=dtype,
            seed=SEED,
            batch_size=BATCH_SIZE,
            eval_steps=EVAL_STEPS,
            save_steps=SAVE_STEPS,
            patience=PATIENCE,
            min_delta=MIN_DELTA,
            weight_decay=WEIGHT_DECAY,
            resume=not args.no_resume,
            last_weights_path=last_weights,
            n_pairs=N_PAIRS,
            generators=GENERATORS,
        )
    else:
        model = PoolTrainingModel(embed_dim).to(device)
        restore_model(model, checkpoint["model"])

    train_s = train_f = None
    evaluate_all(
        model,
        checkpoint,
        validation,
        lambda current, split, mode, rows: predict_rows(current, rows, f"{split}/{mode}"),
        read_split=read_split,
        output=out,
        score_prefix=BASELINE,
    )


if __name__ == "__main__":
    main()
