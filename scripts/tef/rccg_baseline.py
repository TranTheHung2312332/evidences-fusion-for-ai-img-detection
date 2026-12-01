"""Routed Coalition Cross-Attention with Grouped Evidence (RCCG) baseline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import OrderedDict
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
from src.provenance import GENERATORS, IMAGE_COLUMNS, MASK_RATIOS, SCENARIO_RATIOS, effective_to_text, natural_to_effective
from src.tef_common import (
    DEFAULT_INSTRUCTION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    RoutedCoalitionHead,
    allowed_attention,
    configure_determinism,
    evaluate_all,
    fit_tef,
    micro_batches,
    read_semantics,
    restore_model,
)

BASELINE = "rccg"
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
MAX_LENGTH = 16384
MICRO_BATCH_SIZE = 1
MICRO_TOKEN_BUDGET = 16384 * 2
TOKENIZATION_CACHE_CAPACITY = 1024
P_TOKEN_BUDGET = 512
GRADIENT_CHECKPOINTING = True
SDPA_BACKEND = "math"
GRAD_CLIP_NORM = 1.0
N_PAIRS = 10017
REPO = "NasrinImp/COCO_AI"
REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"

SRS_DESCRIPTIONS = (
    "Mean feature similarity between the original image and its low-frequency version",
    "Standard deviation of feature similarity between the original image and its low-frequency version",
    "Mean feature similarity between the original image and its high-frequency version",
    "Standard deviation of feature similarity between the original image and its high-frequency version",
    "Mean feature similarity between the low-frequency and high-frequency versions",
    "Standard deviation of feature similarity between the low-frequency and high-frequency versions",
)
SCORE_EDGES = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
SCORE_LEVELS = (
    "extremely low",
    "very low",
    "low",
    "moderately low",
    "slightly low",
    "moderate",
    "slightly high",
    "moderately high",
    "high",
    "very high",
    "extremely high",
)
SRS_LEVELS = ("very low", "low", "medium", "high", "very high")
SEMANTIC_SECTIONS = ("SCENE SUMMARY", "SUSPICIOUS OBSERVATIONS", "OBSERVATION LIMITATIONS")
UNIT_NAMES = ("S_scene", "S_observations", "S_limitations", "F_score", "F_orig_low", "F_orig_high", "F_low_high", "P")
ROUTED_NAMES = (*UNIT_NAMES, "SF", "SP", "FP", "SFP")
BINARY_UNITS = ((0, 1, 2, 3, 4, 5, 6), (0, 1, 2, 7), (3, 4, 5, 6, 7))
POOL_OFFSET = 1 + len(UNIT_NAMES)
PAD_GROUP = POOL_OFFSET + len(ROUTED_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval RCCG grouped-evidence baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def semantic_texts(report: str | None) -> tuple[str | None, str | None, str | None]:
    if not report:
        return (None, None, None)
    pattern = r"^[ \t#*]*(" + "|".join(SEMANTIC_SECTIONS) + r")[ \t*:]*\r?$"
    chunks = re.split(pattern, report, flags=re.IGNORECASE | re.MULTILINE)
    sections = {chunks[i].upper(): chunks[i + 1].strip() for i in range(1, len(chunks), 2)}
    return tuple("[SEMANTIC: " + name + "]\n" + sections[name] if sections.get(name) else None for name in SEMANTIC_SECTIONS)


def make_grouped_routing_table() -> torch.Tensor:
    table = torch.zeros(PAD_GROUP + 1, PAD_GROUP + 1, dtype=torch.bool)
    table[0, 0] = True
    for unit in range(len(UNIT_NAMES)):
        content, pool = unit + 1, POOL_OFFSET + unit
        table[pool, [0, content, pool]] = True
        if unit < 3:
            table[content, [0, 1, 2, 3]] = True
        else:
            table[content, [0, content, pool]] = True
    for index, members in enumerate(BINARY_UNITS, start=len(UNIT_NAMES)):
        pool = POOL_OFFSET + index
        table[pool, [0, pool]] = True
        table[pool, [POOL_OFFSET + unit for unit in members]] = True
    table[PAD_GROUP - 1, [0, *range(POOL_OFFSET, PAD_GROUP)]] = True
    table[PAD_GROUP, PAD_GROUP] = True
    return table


class GroupedRoutedInputBuilder:
    def __init__(self, tokenizer, instruction: str, max_length: int = 16384, cache_capacity: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache_capacity = cache_capacity
        self.cache: OrderedDict[tuple, dict] = OrderedDict()
        self.instruction_ids = self._tokenize("Instruct: " + instruction + "\nQuery:")

    def _tokenize(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]

    def layout(self, parts: tuple[str | None, ...]) -> dict:
        key = tuple(parts)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        available = [part is not None for part in parts]
        s, f, p = any(available[:3]), any(available[3:7]), available[7]
        pool_valid = available + [s and f, s and p, f and p, s and f and p]
        ids = list(self.instruction_ids)
        groups = [0] * len(ids)
        valid = [True] * len(ids)
        pool_ids = [-1] * len(ids)
        for unit, text in enumerate(parts):
            if text is None:
                continue
            tokens = self._tokenize("\n\n" + text)
            ids.extend(tokens)
            groups.extend([unit + 1] * len(tokens))
            valid.extend([True] * len(tokens))
            pool_ids.extend([-1] * len(tokens))
        positions = []
        for index, is_valid in enumerate(pool_valid):
            positions.append(len(ids))
            ids.append(self.tokenizer.pad_token_id)
            groups.append(POOL_OFFSET + index if is_valid else PAD_GROUP)
            valid.append(is_valid)
            pool_ids.append(index if is_valid else -1)
        if len(ids) > self.max_length:
            raise ValueError(f"Packed input has {len(ids)} tokens > MAX_LENGTH={self.max_length}; no truncation.")
        item = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "groups": torch.tensor(groups, dtype=torch.long),
            "valid": torch.tensor(valid, dtype=torch.bool),
            "pool_ids": torch.tensor(pool_ids, dtype=torch.long),
            "pool_positions": torch.tensor(positions, dtype=torch.long),
            "pool_valid": torch.tensor(pool_valid, dtype=torch.bool),
        }
        if self.cache_capacity:
            self.cache[key] = item
            while len(self.cache) > self.cache_capacity:
                self.cache.popitem(last=False)
        return item

    def pack(self, parts_batch: list[tuple[str | None, ...]], device: torch.device | None = None) -> dict:
        layouts = [self.layout(parts) for parts in parts_batch]
        width = max(len(item["input_ids"]) for item in layouts)
        result = {
            "input_ids": torch.full((len(layouts), width), self.tokenizer.pad_token_id, dtype=torch.long),
            "groups": torch.full((len(layouts), width), PAD_GROUP, dtype=torch.long),
            "valid": torch.zeros(len(layouts), width, dtype=torch.bool),
            "pool_ids": torch.full((len(layouts), width), -1, dtype=torch.long),
            "pool_positions": torch.stack([item["pool_positions"] for item in layouts]),
            "pool_valid": torch.stack([item["pool_valid"] for item in layouts]),
        }
        for index, item in enumerate(layouts):
            length = len(item["input_ids"])
            for name in ("input_ids", "groups", "valid", "pool_ids"):
                result[name][index, :length] = item[name]
        return {name: value.to(device) for name, value in result.items()} if device is not None else result


class GroupedRoutedEvidenceModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.backbone.config.reference_compile = False
        self.gradient_checkpointing = GRADIENT_CHECKPOINTING
        self.sdpa_backend = SDPA_BACKEND
        self.register_buffer("routing_table", make_grouped_routing_table(), persistent=False)
        dim = backbone.config.hidden_size
        initial = backbone.get_input_embeddings().weight[backbone.config.cls_token_id].detach().float()
        self.pool_tokens = nn.Parameter(
            initial.repeat(len(ROUTED_NAMES), 1) + torch.randn(len(ROUTED_NAMES), dim, device=initial.device) * 0.02
        )
        self.head = RoutedCoalitionHead(dim, len(ROUTED_NAMES), HEAD_DIM, REASONER_LAYERS, REASONER_HEADS, DROPOUT).to(initial.device)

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
    out = resolve_experiments_dir(root) / BASELINE
    weights = weight_dir / f"{BASELINE}.pt"

    seed_all(SEED)
    dtype = configure_determinism(SDPA_BACKEND)
    device = get_device()
    resume = not args.no_resume

    checkpoint = None
    instruction = DEFAULT_INSTRUCTION
    p_budget = P_TOKEN_BUDGET
    f_thresholds = None
    if (args.mode == "eval" or resume) and weights.is_file():
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        saved = checkpoint["run_config"]
        instruction = saved["instruction"]
        p_budget = saved["provenance_token_budget"]
        f_thresholds = np.asarray(saved["forensic_thresholds"], dtype=np.float64)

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
    builder = GroupedRoutedInputBuilder(tokenizer, instruction, MAX_LENGTH, TOKENIZATION_CACHE_CAPACITY)

    def forensic_text_grouped(logit: float, srs) -> tuple[str, ...]:
        score = float(np.exp(-np.logaddexp(0.0, -float(logit))))
        level = SCORE_LEVELS[np.searchsorted(SCORE_EDGES, score, side="right")]
        units = [f"[FORENSIC: SPAI SCORE]\nAccording to the forensic detector, the likelihood that this image is AI-generated is {level}."]
        pairs = ("ORIGINAL–LOW FREQUENCY", "ORIGINAL–HIGH FREQUENCY", "LOW–HIGH FREQUENCY")
        for pair, name in enumerate(pairs):
            lines = ["[FORENSIC: " + name + "]"]
            for index in (2 * pair, 2 * pair + 1):
                lvl = SRS_LEVELS[np.searchsorted(f_thresholds[:, index], srs[index], side="right")]
                lines.append(f"{SRS_DESCRIPTIONS[index]}: {lvl} relative to the training reference distribution.")
            units.append("\n".join(lines))
        return tuple(units)

    def evidence_texts(report, forensic, effective):
        return (*semantic_texts(report), *forensic, effective_to_text(effective, tokenizer, p_budget))

    def read_train():
        nonlocal f_thresholds
        semantic = read_semantics(data_dir, "train")
        folder = data_dir / "features/f/train"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        forensic_raw = {}
        chunk_pairs = manifest["chunk_pairs"]
        for start in tqdm(range(0, N_PAIRS, chunk_pairs), desc="Read F train", unit="chunk"):
            with np.load(folder / "chunks" / f"{start:05d}.npz", allow_pickle=False) as data:
                ids = np.arange(start, min(start + chunk_pairs, N_PAIRS))
                for i, pair_id in enumerate(ids):
                    for j, column in enumerate(IMAGE_COLUMNS):
                        forensic_raw[int(pair_id), column] = (float(data["features"][i, j, -1]), data["srs_summary"][i, j].copy())
        if f_thresholds is None:
            reference = np.stack([forensic_raw[i, col][1] for i in range(N_PAIRS) for col in ("coco_image", GENERATORS[i % len(GENERATORS)])])
            f_thresholds = np.quantile(reference, (0.2, 0.4, 0.6, 0.8), axis=0)
        forensic = {key: forensic_text_grouped(*values) for key, values in forensic_raw.items()}
        return semantic, forensic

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
            forensic = {name: forensic_text_grouped(data["logits"][i], data["srs_summary"][i]) for i, name in enumerate(names)}
        rows = []
        for record in sorted(provenance, key=lambda row: row["image_name"]):
            name = record["image_name"]
            meta = metadata[name]
            effective = record["effective"] if mode == "controlled" else natural_to_effective(record["natural"])
            item = {
                "image_name": name,
                "label": int(meta["label"]),
                "source": meta["source"],
                "generator": meta["generator"],
                "scenario": record["assignment"]["scenario"],
            }
            item["texts"] = evidence_texts(semantic.get(name), forensic[name], effective)
            item["available"] = item["texts"][7] is not None
            rows.append(item)
        return rows

    train_s = train_f = None
    if args.mode == "train":
        train_s, train_f = read_train()
    validation = read_split("validation", "controlled")

    def backward_image_batch(model, rows, _epoch, scaler):
        parts = [
            evidence_texts(train_s.get((row["pair_id"], row["generator"] if row["label"] else "coco_image")), train_f[row["pair_id"], row["generator"] if row["label"] else "coco_image"], row["effective"])
            for row in rows
        ]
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
            parts = [tuple(row["texts"]) for row in batch]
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
            "instruction": instruction,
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
            "forensic_thresholds": f_thresholds.tolist(),
            "provenance_token_budget": p_budget,
            "pool_tokens_frozen": False,
            "pooling_order": list(ROUTED_NAMES),
            "routing_table": make_grouped_routing_table().tolist(),
            "micro_batch_size": MICRO_BATCH_SIZE,
            "micro_token_budget": MICRO_TOKEN_BUDGET,
            "gradient_checkpointing": GRADIENT_CHECKPOINTING,
            "sdpa_backend": SDPA_BACKEND,
            "grad_clip_norm": GRAD_CLIP_NORM,
        }
        model, checkpoint = fit_tef(
            lambda: GroupedRoutedEvidenceModel(backbone),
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
        model = GroupedRoutedEvidenceModel(backbone).to(device)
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
