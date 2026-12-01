"""Separate Coalition Self-Attention (SCSA) baseline using pooled features from SCCA."""

from __future__ import annotations

import argparse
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

from src.common import atomic_torch_save, get_device, resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir, seed_all
from src.provenance import GENERATORS, MASK_RATIOS, SCENARIO_RATIOS, build_epoch
from src.tef_common import (
    COALITION_NAMES,
    COALITIONS,
    CoalitionSelfAttentionHead,
    DEFAULT_INSTRUCTION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    TokenBatchEncoder,
    TokenPooler,
    coalition_texts,
    configure_determinism,
    cpu_state,
    evaluate_all,
    fit_tef,
    read_coalition_split,
    read_semantics,
    read_train_forensic_texts,
)

BASELINE = "scsa"
SOURCE_BASELINE = "scca"
SEED = 42
EPOCHS = 12
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 0.01
EVAL_STEPS = 100
SAVE_STEPS = 10
PATIENCE = 5
MIN_DELTA = 1e-4
HEAD_DIM = 128
POOL_DIM = 128
PROJECTION_HIDDEN_DIM = 256
REASONER_LAYERS = 2
REASONER_HEADS = 4
DROPOUT = 0.1
READOUT_NORM_EPS = 1e-6
P_TOKEN_BUDGET = 512
MAX_LENGTH = 4096
ENCODE_BATCH_SIZE = 4
ENCODE_TOKEN_BUDGET = 8192
TOKEN_CACHE_MB = 256
N_PAIRS = 10017
REPO = "NasrinImp/COCO_AI"
REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval SCSA baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    out = resolve_experiments_dir(root) / BASELINE / "fusion"
    weights = weight_dir / f"{BASELINE}.pt"
    source_weights = weight_dir / f"{SOURCE_BASELINE}.pt"
    frozen_features_dir = data_dir / "features" / BASELINE

    seed_all(SEED)
    dtype = configure_determinism("auto")
    device = get_device()
    resume = not args.no_resume

    checkpoint = None
    if (args.mode == "eval" or resume) and weights.is_file():
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)

    if checkpoint is not None:
        source, source_run = checkpoint["source"], checkpoint["source_run_config"]
        pool_state = checkpoint["pooler"]
    else:
        source_ckpt = torch.load(source_weights, map_location="cpu", weights_only=True)
        source_run = source_ckpt["run_config"]
        pool_state = source_ckpt["pooler"]
        source = {"baseline": SOURCE_BASELINE, "weights": str(source_weights), "step": source_ckpt["step"], "epoch": source_ckpt["epoch"]}
        del source_ckpt

    p_budget = source_run.get("provenance_token_budget", P_TOKEN_BUDGET)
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
        attention_query_chunk=None,
    )

    pooler = TokenPooler(embed_dim, POOL_DIM).to(device)
    pooler.load_state_dict(pool_state)
    pooler.eval().requires_grad_(False)
    pool_extra = {"pooler": cpu_state(pooler), "source": source, "source_run_config": source_run}

    def read_split(split: str, mode: str = "controlled") -> list[dict]:
        return read_coalition_split(data_dir, split, mode, tokenizer, p_budget)

    train_s = train_f = None
    if args.mode == "train":
        train_s = read_semantics(data_dir, "train")
        train_f = read_train_forensic_texts(data_dir, N_PAIRS)

    validation = read_split("validation", "controlled")

    def batch_texts(rows: list[dict]) -> list[list[str | None]]:
        return [
            coalition_texts(
                train_s.get((row["pair_id"], row["generator"] if row["label"] else "coco_image")),
                train_f[row["pair_id"], row["generator"] if row["label"] else "coco_image"],
                row["effective"],
                tokenizer,
                p_budget,
            )
            for row in rows
        ]

    @torch.no_grad()
    def frozen_features(text_lists):
        valid = torch.tensor([[text is not None for text in texts] for texts in text_lists], dtype=torch.bool)
        texts = list(dict.fromkeys(text for item in text_lists for text in item if text is not None))
        lookup = {}
        for indices, hidden, mask in encoder.batches(texts):
            for index, vector in zip(indices, pooler(hidden, mask).cpu()):
                lookup[texts[index]] = vector
        vectors = torch.zeros(len(text_lists), len(COALITIONS), embed_dim)
        for i, item in enumerate(text_lists):
            for j, text in enumerate(item):
                if text is not None:
                    vectors[i, j] = lookup[text]
        return {"vectors": vectors, "valid": valid}

    def split_vectors(split: str, mode: str, rows: list[dict]):
        path = frozen_features_dir / f"{split}_{mode}.pt"
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        chunks = [frozen_features([row["texts"] for row in rows[start : start + BATCH_SIZE]]) for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"Encode {split}/{mode}")]
        features = {key: torch.cat([chunk[key] for chunk in chunks]) for key in ("vectors", "valid")}
        atomic_torch_save(features, path)
        return features

    cached_epoch = None
    cached_features = None

    def epoch_features(epoch: int):
        nonlocal cached_epoch, cached_features
        if cached_epoch == epoch:
            return cached_features
        path = frozen_features_dir / f"train_{epoch}.pt"
        if path.is_file():
            features = torch.load(path, map_location="cpu", weights_only=True)
        else:
            rows = build_epoch(epoch, n_pairs=N_PAIRS, generators=GENERATORS, seed=SEED)
            chunks = [frozen_features(batch_texts(rows[start : start + BATCH_SIZE])) for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"Encode train {epoch + 1}")]
            features = {key: torch.cat([chunk[key] for chunk in chunks]) for key in ("vectors", "valid")}
            atomic_torch_save(features, path)
        cached_epoch, cached_features = epoch, features
        return features

    def backward_fusion_batch(model, rows, epoch, scaler):
        features = epoch_features(epoch)
        indices = torch.tensor([2 * row["pair_id"] + row["label"] for row in rows])
        labels = torch.tensor([row["label"] for row in rows], dtype=torch.float32, device=device)
        logits = model(features["vectors"][indices].to(device), features["valid"][indices].to(device))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        scaler.scale(loss).backward()
        return loss.item()

    @torch.no_grad()
    def predict_features(model, features) -> np.ndarray:
        model.eval()
        scores = []
        for start in range(0, len(features["vectors"]), BATCH_SIZE):
            scores.extend(
                torch.sigmoid(
                    model(features["vectors"][start : start + BATCH_SIZE].to(device), features["valid"][start : start + BATCH_SIZE].to(device))
                )
                .cpu()
                .tolist()
            )
        return np.asarray(scores)

    validation_features = split_vectors("validation", "controlled", validation)

    if args.mode == "train":
        run = {
            "baseline": BASELINE,
            "stage": "fusion",
            "model": DEFAULT_MODEL_ID,
            "model_revision": DEFAULT_MODEL_REVISION,
            "instruction": DEFAULT_INSTRUCTION,
            "provenance_token_budget": p_budget,
            "max_length": MAX_LENGTH,
            "backbone_frozen": True,
            "head_dim": HEAD_DIM,
            "pool_dim": POOL_DIM,
            "projection_hidden_dim": PROJECTION_HIDDEN_DIM,
            "readout_norm_eps": READOUT_NORM_EPS,
            "reasoner_layers": REASONER_LAYERS,
            "reasoner_heads": REASONER_HEADS,
            "dropout": DROPOUT,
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
            "train_repo": REPO,
            "train_revision": REVISION,
            "scenario_ratios": list(SCENARIO_RATIOS),
            "mask_ratios": list(MASK_RATIOS),
            "pooling": "shared_query_attention_l2",
            "pooler_frozen": True,
            "projection": "shared_mlp_gelu",
            "sdpa_backend": "auto",
            "pooling_order": list(COALITION_NAMES),
        }
        model, checkpoint = fit_tef(
            lambda: CoalitionSelfAttentionHead(embed_dim, HEAD_DIM, PROJECTION_HIDDEN_DIM, REASONER_LAYERS, REASONER_HEADS, DROPOUT, READOUT_NORM_EPS),
            backward_fusion_batch,
            lambda current: predict_features(current, validation_features),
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
            resume=resume,
            extra=pool_extra,
            n_pairs=N_PAIRS,
            generators=GENERATORS,
        )
    else:
        model = CoalitionSelfAttentionHead(embed_dim, HEAD_DIM, PROJECTION_HIDDEN_DIM, REASONER_LAYERS, REASONER_HEADS, DROPOUT, READOUT_NORM_EPS).to(device)
        model.load_state_dict(checkpoint["model"])

    train_s = train_f = None
    evaluate_all(
        model,
        checkpoint,
        validation,
        lambda current, split, mode, rows: predict_features(current, split_vectors(split, mode, rows)),
        read_split=read_split,
        output=out,
        score_prefix=BASELINE,
    )


if __name__ == "__main__":
    main()
