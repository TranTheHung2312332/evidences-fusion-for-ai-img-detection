"""Routed Coalition Self-Attention (RCSA) baseline using frozen pool tokens from RCCA."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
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
    RoutedInputBuilder,
    allowed_attention,
    coalition_texts,
    configure_determinism,
    evaluate_all,
    fit_tef,
    make_coalition_routing_table,
    read_coalition_split,
    read_semantics,
    read_train_forensic_texts,
)

BASELINE = "rcsa"
SOURCE_BASELINE = "rcca"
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
PROJECTION_HIDDEN_DIM = 256
REASONER_LAYERS = 2
REASONER_HEADS = 4
DROPOUT = 0.1
READOUT_NORM_EPS = 1e-6
P_TOKEN_BUDGET = 512
MAX_LENGTH = 4096
TOKENIZATION_CACHE_CAPACITY = 1024
SDPA_BACKEND = "math"
N_PAIRS = 10017
REPO = "NasrinImp/COCO_AI"
REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval RCSA baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


class FrozenRoutedReadout(nn.Module):
    def __init__(self, backbone, pool_tokens: torch.Tensor, sdpa_backend: str = "math"):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.pool_tokens = nn.Parameter(pool_tokens.detach().float().clone(), requires_grad=False)
        self.sdpa_backend = sdpa_backend
        self.register_buffer("routing_table", make_coalition_routing_table(), persistent=False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def _run_layer(self, layer, hidden, bias, position_ids):
        ctx = sdpa_kernel(backends=[SDPBackend.MATH]) if self.sdpa_backend == "math" else nullcontext()
        with ctx:
            return layer(hidden, attention_mask=bias, sliding_window_mask=bias, position_ids=position_ids, output_attentions=False)[0]

    @torch.no_grad()
    def encode_pools(self, packed):
        base = self.backbone.get_input_embeddings()(packed["input_ids"])
        learned = self.pool_tokens[packed["pool_ids"].clamp_min(0)].to(base.dtype)
        selected = (packed["pool_ids"] >= 0) & packed["valid"]
        inputs = torch.where(selected.unsqueeze(-1), learned, base)
        hidden = self.backbone.embeddings(inputs_embeds=inputs)
        allowed = allowed_attention(packed["groups"], packed["valid"], self.routing_table)
        bias = torch.zeros(allowed.shape, device=hidden.device, dtype=hidden.dtype).masked_fill(~allowed, float("-inf"))
        position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        for layer in self.backbone.layers:
            hidden = self._run_layer(layer, hidden, bias, position_ids)
        hidden = self.backbone.final_norm(hidden)
        pools = hidden[torch.arange(len(hidden), device=hidden.device).unsqueeze(1), packed["pool_positions"]].float()
        pools = nn.functional.normalize(pools, p=2, dim=-1, eps=1e-08)
        return pools.masked_fill(~packed["pool_valid"].unsqueeze(-1), 0.0)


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
    dtype = configure_determinism(SDPA_BACKEND)
    device = get_device()
    resume = args.resume

    checkpoint = None
    if (args.mode == "eval" or resume) and weights.is_file():
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)

    if checkpoint is not None:
        source, source_run = checkpoint["source"], checkpoint["source_run_config"]
        pool_state = checkpoint["pool_tokens"]
    else:
        source_ckpt = torch.load(source_weights, map_location="cpu", weights_only=True)
        source_run = source_ckpt["run_config"]
        pool_state = source_ckpt["model"]["pool_tokens"]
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
    builder = RoutedInputBuilder(tokenizer, DEFAULT_INSTRUCTION, MAX_LENGTH, TOKENIZATION_CACHE_CAPACITY)
    readout = FrozenRoutedReadout(backbone, pool_state, SDPA_BACKEND).to(device)
    pool_extra = {"pool_tokens": readout.pool_tokens.detach().float().cpu().clone(), "source": source, "source_run_config": source_run}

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
        parts = [tuple(texts[:3]) for texts in text_lists]
        valid = torch.tensor([[all(item[i] is not None for i in coalition) for coalition in COALITIONS] for item in parts], dtype=torch.bool)
        vectors = [readout.encode_pools(builder.pack([item], device))[0].cpu() for item in parts]
        return {"vectors": torch.stack(vectors), "valid": valid}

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
            "pool_dim": HEAD_DIM,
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
            "pooling": "routed_seven_outputs_l2",
            "pool_tokens_frozen": True,
            "projection": "shared_mlp_gelu",
            "sdpa_backend": SDPA_BACKEND,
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
