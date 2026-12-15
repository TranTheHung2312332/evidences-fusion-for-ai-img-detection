"""Routed Coalition Cross-Attention (RCCA) baseline."""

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
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from src.common import get_device, resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir, seed_all
from src.provenance import GENERATORS, MASK_RATIOS, SCENARIO_RATIOS, effective_to_text
from src.tef_common import (
    COALITION_NAMES,
    DEFAULT_INSTRUCTION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    RoutedCoalitionHead,
    RoutedInputBuilder,
    allowed_attention,
    configure_determinism,
    evaluate_all,
    fit_tef,
    make_coalition_routing_table,
    micro_batches,
    read_coalition_split,
    read_semantics,
    read_train_forensic_texts,
    restore_model,
)

BASELINE = "rcca"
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
REASONER_LAYERS = 2
REASONER_HEADS = 4
DROPOUT = 0.1
P_TOKEN_BUDGET = 512
MAX_LENGTH = 16384
MICRO_BATCH_SIZE = 1
MICRO_TOKEN_BUDGET = 16384 * 2
TOKENIZATION_CACHE_CAPACITY = 1024
GRADIENT_CHECKPOINTING = True
SDPA_BACKEND = "math"
GRAD_CLIP_NORM = 1.0
N_PAIRS = 10017
REPO = "NasrinImp/COCO_AI"
REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval RCCA baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


class RoutedEvidenceModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.backbone.config.reference_compile = False
        self.gradient_checkpointing = GRADIENT_CHECKPOINTING
        self.sdpa_backend = SDPA_BACKEND
        self.register_buffer("routing_table", make_coalition_routing_table(), persistent=False)
        dim = backbone.config.hidden_size
        initial = backbone.get_input_embeddings().weight[backbone.config.cls_token_id].detach().float()
        self.pool_tokens = nn.Parameter(initial.repeat(7, 1) + torch.randn(7, dim, device=initial.device) * 0.02)
        self.head = RoutedCoalitionHead(dim, len(COALITION_NAMES), HEAD_DIM, REASONER_LAYERS, REASONER_HEADS, DROPOUT).to(initial.device)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _run_layer(self, layer, hidden, bias, position_ids):
        ctx = sdpa_kernel(backends=[SDPBackend.MATH]) if self.sdpa_backend == "math" else nullcontext()
        with ctx:
            return layer(hidden, attention_mask=bias, sliding_window_mask=bias, position_ids=position_ids, output_attentions=False)[0]

    def encode_pools(self, packed, return_hidden: bool = False):
        base = self.backbone.get_input_embeddings()(packed["input_ids"])
        learned = self.pool_tokens[packed["pool_ids"].clamp_min(0)].to(base.dtype)
        selected = (packed["pool_ids"] >= 0) & packed["valid"]
        inputs = torch.where(selected.unsqueeze(-1), learned, base)
        hidden = self.backbone.embeddings(inputs_embeds=inputs)
        allowed = allowed_attention(packed["groups"], packed["valid"], self.routing_table)
        bias = torch.zeros(allowed.shape, device=hidden.device, dtype=hidden.dtype).masked_fill(~allowed, float("-inf"))
        position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        for layer in self.backbone.layers:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                hidden = activation_checkpoint(lambda value, current=layer: self._run_layer(current, value, bias, position_ids), hidden, use_reentrant=False)
            else:
                hidden = self._run_layer(layer, hidden, bias, position_ids)
        hidden = self.backbone.final_norm(hidden)
        pools = hidden[torch.arange(len(hidden), device=hidden.device).unsqueeze(1), packed["pool_positions"]].float()
        pools = nn.functional.normalize(pools, p=2, dim=-1, eps=1e-08)
        pools = pools.masked_fill(~packed["pool_valid"].unsqueeze(-1), 0.0)
        return (pools, hidden) if return_hidden else pools

    def forward(self, packed):
        return self.head(self.encode_pools(packed), packed["pool_valid"])

    def trainable_state(self):
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items() if not name.startswith("backbone.")}

    def load_trainable_state(self, state):
        self.load_state_dict(state, strict=False)


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    out = resolve_experiments_dir(root) / (f"{BASELINE}_eval" if args.mode == "eval" else BASELINE)
    weights = weight_dir / f"{BASELINE}.pt"

    seed_all(SEED)
    dtype = configure_determinism(SDPA_BACKEND)
    device = get_device()
    resume = not args.no_resume

    checkpoint = None
    p_budget = P_TOKEN_BUDGET
    if args.mode == "eval" or (resume and weights.is_file()):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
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
    builder = RoutedInputBuilder(tokenizer, DEFAULT_INSTRUCTION, MAX_LENGTH, TOKENIZATION_CACHE_CAPACITY)

    def read_split(split: str, mode: str = "controlled") -> list[dict]:
        return read_coalition_split(data_dir, split, mode, tokenizer, p_budget)

    train_s = train_f = None
    if args.mode == "train":
        train_s = read_semantics(data_dir, "train")
        train_f = read_train_forensic_texts(data_dir, N_PAIRS)

    validation = read_split("validation", "controlled")

    def train_parts(row: dict):
        column = row["generator"] if row["label"] else "coco_image"
        key = (row["pair_id"], column)
        return (
            "[SEMANTIC]\n" + train_s[key] if key in train_s else None,
            train_f[key],
            effective_to_text(row["effective"], tokenizer, p_budget),
        )

    def backward_image_batch(model, rows, _epoch, scaler):
        parts = [train_parts(row) for row in rows]
        total_loss = 0.0
        for indices in micro_batches(parts, builder, MICRO_BATCH_SIZE, MICRO_TOKEN_BUDGET):
            packed = builder.pack([parts[i] for i in indices], device)
            labels = torch.tensor([rows[i]["label"] for i in indices], dtype=torch.float32, device=device)
            loss_sum = nn.functional.binary_cross_entropy_with_logits(model(packed), labels, reduction="sum")
            scaler.scale(loss_sum / len(rows)).backward()
            total_loss += loss_sum.detach().item()
        return total_loss / len(rows)

    @torch.no_grad()
    def predict_rows(model, rows: list[dict], description: str = "Evaluate") -> np.ndarray:
        model.eval()
        scores = np.empty(len(rows), dtype=np.float64)
        for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=description, unit="batch"):
            batch = rows[start : start + BATCH_SIZE]
            parts = [tuple(row["texts"][:3]) for row in batch]
            for indices in micro_batches(parts, builder, MICRO_BATCH_SIZE, MICRO_TOKEN_BUDGET):
                packed = builder.pack([parts[i] for i in indices], device)
                scores[np.array(indices) + start] = torch.sigmoid(model(packed)).cpu().numpy()
        return scores

    if args.mode == "train":
        run = {
            "baseline": BASELINE,
            "stage": "joint_prompt_and_head",
            "model": DEFAULT_MODEL_ID,
            "model_revision": DEFAULT_MODEL_REVISION,
            "instruction": DEFAULT_INSTRUCTION,
            "provenance_token_budget": p_budget,
            "max_length": MAX_LENGTH,
            "backbone_frozen": True,
            "head_dim": HEAD_DIM,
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
            "pool_tokens_frozen": False,
            "pooling_order": list(COALITION_NAMES),
            "routing_table": make_coalition_routing_table().tolist(),
            "micro_batch_size": MICRO_BATCH_SIZE,
            "micro_token_budget": MICRO_TOKEN_BUDGET,
            "gradient_checkpointing": GRADIENT_CHECKPOINTING,
            "sdpa_backend": SDPA_BACKEND,
            "grad_clip_norm": GRAD_CLIP_NORM,
        }
        model, checkpoint = fit_tef(
            lambda: RoutedEvidenceModel(backbone),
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
            resume=resume,
            grad_clip=GRAD_CLIP_NORM,
            use_scaler=True,
            n_pairs=N_PAIRS,
            generators=GENERATORS,
        )
    else:
        model = RoutedEvidenceModel(backbone).to(device)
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
