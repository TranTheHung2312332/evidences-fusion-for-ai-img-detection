from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.common import atomic_torch_save, display_table, get_device, write_csv, write_json
from src.metrics import metrics_for, select_validation_threshold
from src.provenance import (
    GENERATORS,
    IMAGE_COLUMNS,
    MASK_RATIOS,
    SCENARIO_RATIOS,
    SCENARIOS,
    build_epoch,
    effective_to_text,
    natural_to_effective,
)

EPOCHS = 12
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
EVAL_STEPS = 100
SAVE_STEPS = 100
PATIENCE = 5
MIN_DELTA = 0.0001
LR = 1e-4
S_ENCODER_BATCH_SIZE = 8
WEIGHT_DECAY = 0.01
N_PAIRS = 10017
F_DIM = 1097
PROVENANCE_MODES = ("controlled", "raw")
BRANCHES = ("s", "f", "p")


@dataclass(frozen=True)
class CorrectionConfig:
    label: str = "Multi-Head Residual Correction"
    branches: tuple[str, ...] = ("s", "p")
    heads: int = 4
    use_null: bool = True
    orthogonal_init: bool = True
    direct_context: bool = False


@dataclass(frozen=True)
class Run:
    name: str
    seed: int
    config: CorrectionConfig
    output: Path
    weights: Path


class SFPFusion(nn.Module):
    def __init__(self, dims: dict[str, int]):
        super().__init__()
        self.projections = nn.ModuleDict(
            {branch: nn.Sequential(nn.LayerNorm(dims[branch]), nn.Linear(dims[branch], 128), nn.GELU()) for branch in BRANCHES}
        )
        self.head = nn.Sequential(nn.Linear(386, 128), nn.GELU(), nn.Linear(128, 1))

    def hidden(self, features: dict[str, torch.Tensor], available: dict[str, torch.Tensor]) -> torch.Tensor:
        projected = [self.projections[branch](features[branch]) * available[branch][:, None] for branch in BRANCHES]
        masks = [available[branch][:, None] for branch in BRANCHES if branch != "f"]
        return self.head[0](torch.cat(projected + masks, dim=1))


class CorrectionChannel(nn.Module):
    def __init__(self, memory_dim: int, config: CorrectionConfig, seed: int):
        super().__init__()
        heads = config.heads
        self.heads = heads
        self.head_dim = 128 // heads
        self.memory_norm = nn.LayerNorm(memory_dim)
        self.query = nn.Linear(128, 128)
        self.key = nn.Linear(memory_dim, 128, bias=False)
        self.value = nn.Linear(memory_dim, 128, bias=False)
        null_key = torch.empty(heads, self.head_dim)
        self.null_key = nn.Parameter(null_key) if config.use_null else None
        self.null_bias = nn.Parameter(torch.zeros(heads)) if config.use_null else None
        self.direct_context = config.direct_context
        if not self.direct_context:
            self.updates = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(self.head_dim, self.head_dim), nn.GELU(), nn.Linear(self.head_dim, self.head_dim))
                    for _ in range(heads)
                ]
            )
            self.output = nn.Linear(128, 128, bias=False)
            nn.init.zeros_(self.output.weight)
        nn.init.normal_(null_key, std=0.02)
        nn.init.zeros_(self.query.bias)
        generator = torch.Generator().manual_seed(seed)
        for layer in (self.query, self.key, self.value):
            noise = torch.randn(layer.weight.shape, generator=generator)
            weight = self.orthogonal_rows(noise) if config.orthogonal_init else noise / layer.in_features**0.5
            with torch.no_grad():
                layer.weight.copy_(weight)

    @staticmethod
    def orthogonal_rows(noise: torch.Tensor) -> torch.Tensor:
        q, r = torch.linalg.qr(noise.T, mode="reduced")
        signs = torch.where(r.diagonal() < 0, -1.0, 1.0)
        return (q * signs).T

    def forward(self, state: torch.Tensor, memory: torch.Tensor, token_mask: torch.Tensor, available: torch.Tensor):
        batch, length, _ = memory.shape
        valid = token_mask & available[:, None].bool()
        memory = self.memory_norm(memory)
        query = self.query(state).view(batch, self.heads, self.head_dim)
        keys = self.key(memory).view(batch, length, self.heads, self.head_dim)
        values = self.value(memory).view(batch, length, self.heads, self.head_dim)
        logits = torch.einsum("bhd,blhd->bhl", query, keys) / self.head_dim**0.5
        logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
        if self.null_key is not None:
            null = (query * self.null_key).sum(-1) / self.head_dim**0.5 + self.null_bias
            null = null + valid.sum(-1).clamp(min=1).float().log()[:, None]
            weights = torch.cat([logits, null[:, :, None]], dim=-1).softmax(dim=-1)[:, :, :-1]
        else:
            has_tokens = valid.any(dim=-1)
            safe_logits = logits.masked_fill(~has_tokens[:, None, None], 0.0)
            weights = safe_logits.softmax(dim=-1).masked_fill(~valid[:, None, :], 0.0)
        content_mass = weights.sum(-1)
        context = torch.einsum("bhl,blhd->bhd", weights, values)
        if self.direct_context:
            contribution = context.flatten(1)
        else:
            updates = torch.stack([mlp(context[:, head]) for head, mlp in enumerate(self.updates)], dim=1)
            contribution = self.output(updates.flatten(1))
        return contribution.masked_fill(~valid.any(dim=1, keepdim=True), 0.0), content_mass


class ResidualCorrectionFusion(nn.Module):
    def __init__(self, base: SFPFusion, dims: dict[str, int], config: CorrectionConfig, seed: int):
        super().__init__()
        self.config = config
        self.base = base.eval().requires_grad_(False)
        self.state_norm = nn.LayerNorm(128)
        channels = {branch: CorrectionChannel(dims[branch], config, seed + offset) for branch, offset in (("s", 1000), ("p", 2000))}
        self.channels = nn.ModuleDict({branch: channels[branch] for branch in self.config.branches})

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def classify(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.base.head[2](self.base.head[1](hidden)).squeeze(-1)

    def forward_details(
        self,
        features: dict[str, torch.Tensor],
        available: dict[str, torch.Tensor],
        *,
        enable_delta_s: bool = True,
        enable_delta_p: bool = True,
    ):
        base_hidden = self.base.hidden(features, available)
        state = self.state_norm(base_hidden)
        enabled = {"s": enable_delta_s, "p": enable_delta_p}
        parts, masses = [], []
        for branch in self.config.branches:
            if enabled.get(branch, True):
                contribution, content_mass = self.channels[branch](
                    state, features[f"{branch}_tokens"], features[f"{branch}_token_mask"], available[branch]
                )
            else:
                contribution = torch.zeros_like(state)
                content_mass = state.new_zeros((state.shape[0], self.config.heads))
            parts.append(contribution)
            masses.append(content_mass)
        hidden = base_hidden + torch.stack(parts, dim=1).sum(dim=1)
        return self.classify(hidden), self.classify(base_hidden), torch.stack(masses, dim=1)

    def forward(
        self,
        features: dict[str, torch.Tensor],
        available: dict[str, torch.Tensor],
        *,
        enable_delta_s: bool = True,
        enable_delta_p: bool = True,
    ) -> torch.Tensor:
        return self.forward_details(
            features,
            available,
            enable_delta_s=enable_delta_s,
            enable_delta_p=enable_delta_p,
        )[0]


def run_rc_experiment(
    runs: list[Run],
    *,
    data_dir: Path,
    weight_dir: Path,
    summary_out: Path,
    mode: str = "train",
    resume: bool = True,
    splits: tuple[str, ...] = ("validation", "test"),
    is_ablation: bool = False,
) -> None:
    """Execute training/evaluation/summarization for RC baseline or RC ablation suite."""
    device = get_device()
    base_weights = weight_dir / "sfp.pt"
    f_features = data_dir / "features/f"
    s_features = data_dir / "features/s/pooled"
    s_chunk_size = 1024

    def read_test_metrics(run: Run) -> pd.DataFrame:
        records = []
        for prov_mode in PROVENANCE_MODES:
            prefix = "test" if prov_mode == "controlled" else "test_raw"
            report_data = json.loads((run.output / f"{prefix}_metrics.json").read_text(encoding="utf-8"))
            frame = pd.read_csv(run.output / f"{prefix}_predictions.csv", float_precision="round_trip")
            labels, scores = frame.label.to_numpy(), frame.score.to_numpy()
            row = {
                "configuration": run.name,
                "configuration_label": run.config.label,
                "seed": run.seed,
                "mode": prov_mode,
                "best_step": report_data["checkpoint_step"],
            }
            for rule, threshold in (("fixed_0_5", 0.5), ("validation", report_data["threshold"])):
                predictions = scores >= threshold
                point = dict(row, threshold_rule=rule, threshold=threshold)
                records.append(dict(point, metric="accuracy", value=accuracy_score(labels, predictions)))
                records.append(dict(point, metric="macro_f1", value=f1_score(labels, predictions, average="macro", zero_division=0)))
            point = dict(row, threshold_rule="score", threshold=None)
            records.append(dict(point, metric="roc_auc", value=roc_auc_score(labels, scores)))
            records.append(dict(point, metric="average_precision", value=average_precision_score(labels, scores)))
        return pd.DataFrame(
            records,
            columns=["configuration", "configuration_label", "seed", "mode", "threshold_rule", "threshold", "best_step", "metric", "value"],
        )

    completed: dict[tuple[str, int], pd.DataFrame] = {}
    pending: list[Run] = []
    for run in runs:
        if (run.output / "metrics.csv").is_file():
            completed[run.name, run.seed] = read_test_metrics(run)
        else:
            pending.append(run)

    if mode in ("train", "eval") and pending:
        s_checkpoint = torch.load(weight_dir / "s.pt", map_location="cpu", weights_only=True)
        s_run = s_checkpoint["run_config"]
        s_dim = s_checkpoint["model"]["pooler.dense.weight"].shape[0]
        s_zero = np.zeros(s_dim, dtype=np.float32)

        p_checkpoint = torch.load(weight_dir / "p.pt", map_location="cpu", weights_only=True)
        p_settings = p_checkpoint["run_config"]
        p_token_budget = p_settings.get("provenance_token_budget", 512)
        p_state = {k.removeprefix("encoder."): v for k, v in p_checkpoint["model"].items() if k.startswith("encoder.")}
        p_tokenizer = AutoTokenizer.from_pretrained(p_settings["model"], revision=p_settings.get("model_revision"))
        p_encoder = AutoModel.from_config(AutoConfig.from_pretrained(p_settings["model"], revision=p_settings.get("model_revision"))).float()
        p_encoder.load_state_dict(p_state)
        p_encoder.to(device).eval().requires_grad_(False)
        p_dim = p_encoder.config.hidden_size
        del p_checkpoint, p_state

        s_model = s_tokenizer = None
        semantic_text: dict[str, dict] = {}
        s_token_cache: dict = {}
        p_token_cache: dict = {}

        def load_s_encoder():
            nonlocal s_model, s_tokenizer
            if s_model is None:
                s_tokenizer = AutoTokenizer.from_pretrained(s_run["model"], revision=s_run["model_revision"])
                s_model = AutoModelForSequenceClassification.from_pretrained(s_run["model"], revision=s_run["model_revision"], num_labels=2).float().to(device)
                s_model.load_state_dict(s_checkpoint["model"], strict=False)
                s_model.eval().requires_grad_(False)

        @torch.no_grad()
        def encode_s(texts: list[str]) -> np.ndarray:
            load_s_encoder()
            vectors = []
            for start in range(0, len(texts), S_ENCODER_BATCH_SIZE):
                tokens = s_tokenizer(texts[start : start + S_ENCODER_BATCH_SIZE], padding=True, truncation=True, max_length=s_run["max_length"], return_tensors="pt")
                hidden = s_model.deberta(**{k: v.to(device) for k, v in tokens.items()}).last_hidden_state
                vectors.append(s_model.pooler(hidden).cpu().numpy())
            return np.concatenate(vectors)

        def semantic_cache(split: str) -> dict:
            path = data_dir / f"features/s/{split}/reports.jsonl"
            records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
            records = [r for r in records if r.get("report", "").strip()]
            key_fn = (lambda r: (int(r["pair_id"]), r["image_column"])) if split == "train" else (lambda r: r["image_name"])
            records.sort(key=key_fn)
            semantic_text[split] = {key_fn(r): r["report"] for r in records}
            shared_folder = s_features / split
            cache_folder = data_dir / "features/s/rc_pooled" / split
            vectors = np.empty((len(records), s_dim), dtype=np.float32)
            for start in tqdm(range(0, len(records), s_chunk_size), desc=f"Cache S {split}", unit="chunk"):
                chunk = records[start : start + s_chunk_size]
                filename = f"{start:06d}.npy"
                shared_file = shared_folder / filename
                cache_file = cache_folder / filename
                if shared_file.is_file():
                    values = np.load(shared_file, allow_pickle=False)
                elif cache_file.is_file():
                    values = np.load(cache_file, allow_pickle=False)
                else:
                    values = encode_s([r["report"] for r in chunk])
                    cache_folder.mkdir(parents=True, exist_ok=True)
                    tmp = cache_file.with_name(cache_file.name + ".tmp")
                    np.save(tmp, values)
                    tmp.with_suffix(".tmp.npy").replace(cache_file) if not tmp.exists() else tmp.replace(cache_file)
                vectors[start : start + len(chunk)] = values
            return {key_fn(record): vector for record, vector in zip(records, vectors)}

        needed_splits = tuple(dict.fromkeys((("train",) if mode == "train" else ()) + ("validation",) + splits))
        semantic = {split: semantic_cache(split) for split in needed_splits}

        train_f = None
        if mode == "train":
            train_f = np.empty((N_PAIRS, len(IMAGE_COLUMNS), F_DIM), dtype=np.float32)
            manifest = json.loads((f_features / "train/manifest.json").read_text(encoding="utf-8"))
            for start in tqdm(range(0, N_PAIRS, manifest["chunk_pairs"]), desc="Load F train", unit="chunk"):
                with np.load(f_features / "train/chunks" / f"{start:05d}.npz", allow_pickle=False) as saved:
                    train_f[saved["pair_ids"]] = saved["features"]

        @torch.no_grad()
        def encode_s_tokens(rows: list[dict]):
            states, masks, pending_items = [], [], []
            for i, row in enumerate(rows):
                cache_key = (row["split"], row["image_name"]) if "image_name" in row else None
                if row["s_available"] and cache_key in s_token_cache:
                    state, mask = s_token_cache[cache_key]
                else:
                    state, mask = torch.zeros(1, s_dim), torch.zeros(1, dtype=torch.bool)
                    if row["s_available"]:
                        pending_items.append((i, cache_key))
                states.append(state)
                masks.append(mask)
            if pending_items:
                load_s_encoder()
            for start in range(0, len(pending_items), S_ENCODER_BATCH_SIZE):
                group = pending_items[start : start + S_ENCODER_BATCH_SIZE]
                tokens = s_tokenizer(
                    [rows[i]["report"] for i, _ in group],
                    padding=True,
                    truncation=True,
                    max_length=s_run["max_length"],
                    return_special_tokens_mask=True,
                    return_tensors="pt",
                )
                special = tokens.pop("special_tokens_mask").bool()
                content = tokens["attention_mask"].bool() & ~special
                hidden = s_model.deberta(**{k: v.to(device) for k, v in tokens.items()}).last_hidden_state
                for j, (i, cache_key) in enumerate(group):
                    length = int(tokens["attention_mask"][j].sum())
                    state = hidden[j, :length].to(dtype=torch.float16)
                    mask = content[j, :length]
                    if cache_key is not None:
                        state, mask = state.cpu().clone(), mask.clone()
                        s_token_cache[cache_key] = (state, mask)
                    states[i], masks[i] = state, mask
            return (
                nn.utils.rnn.pad_sequence([v.to(device=device, dtype=torch.float32) for v in states], batch_first=True),
                nn.utils.rnn.pad_sequence([v.to(device) for v in masks], batch_first=True),
            )

        @torch.no_grad()
        def encode_p_batch(rows: list[dict]):
            pooled, states, masks, pending_items = [], [], [], []
            for i, row in enumerate(rows):
                cache_key = (row["split"], row["provenance_mode"], row["image_name"]) if "image_name" in row else None
                if row["available"] and cache_key in p_token_cache:
                    vector, state, mask = p_token_cache[cache_key]
                else:
                    vector, state, mask = torch.zeros(p_dim), torch.zeros(1, p_dim), torch.zeros(1, dtype=torch.bool)
                    if row["available"]:
                        pending_items.append((i, cache_key))
                pooled.append(vector)
                states.append(state)
                masks.append(mask)
            for start in range(0, len(pending_items), 8):
                group = pending_items[start : start + 8]
                tokens = p_tokenizer(
                    [rows[i]["text"] for i, _ in group],
                    padding=True,
                    truncation=False,
                    return_special_tokens_mask=True,
                    return_tensors="pt",
                )
                special = tokens.pop("special_tokens_mask").bool()
                content = tokens["attention_mask"].bool() & ~special
                hidden = p_encoder(**{k: v.to(device) for k, v in tokens.items()}).last_hidden_state
                attention_mask = tokens["attention_mask"].to(device).unsqueeze(-1)
                vectors = (hidden * attention_mask).sum(1) / attention_mask.sum(1).clamp(min=1)
                for j, (i, cache_key) in enumerate(group):
                    length = int(tokens["attention_mask"][j].sum())
                    vector, state, mask = vectors[j], hidden[j, :length].to(dtype=torch.float16), content[j, :length]
                    if cache_key is not None:
                        vector, state, mask = vector.cpu().clone(), state.cpu().clone(), mask.clone()
                        p_token_cache[cache_key] = (vector, state, mask)
                    pooled[i], states[i], masks[i] = vector, state, mask
            return (
                torch.stack([v.to(device) for v in pooled]),
                nn.utils.rnn.pad_sequence([v.to(device=device, dtype=torch.float32) for v in states], batch_first=True),
                nn.utils.rnn.pad_sequence([v.to(device) for v in masks], batch_first=True),
            )

        def batch_inputs(rows: list[dict], branches: tuple[str, ...]):
            features = {"s": torch.from_numpy(np.stack([r["s"] for r in rows])).to(device), "f": torch.from_numpy(np.stack([r["f"] for r in rows])).to(device)}
            available = {
                "s": torch.tensor([r["s_available"] for r in rows], dtype=torch.float32, device=device),
                "f": torch.ones(len(rows), device=device),
                "p": torch.tensor([r["available"] for r in rows], dtype=torch.float32, device=device),
            }
            if "s" in branches:
                features["s_tokens"], features["s_token_mask"] = encode_s_tokens(rows)
            features["p"], features["p_tokens"], features["p_token_mask"] = encode_p_batch(rows)
            return features, available

        split_rows: dict[tuple[str, str], list[dict]] = {}

        def read_split(split: str, prov_mode: str = "controlled") -> list[dict]:
            cache_key = (split, prov_mode)
            if cache_key in split_rows:
                return split_rows[cache_key]
            metadata = pd.read_csv(data_dir / f"raw/metadata/{split}.csv", keep_default_na=False)
            with np.load(f_features / split / "features.npz", allow_pickle=False) as saved:
                vectors = np.concatenate((saved["embeddings"], saved["logits"][:, None]), axis=1).astype(np.float32)
                f_lookup = dict(zip(saved["image_names"].tolist(), vectors))
            path = data_dir / f"features/p/{split}.jsonl"
            provenance = {r["image_name"]: r for r in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())}
            rows = []
            for meta in metadata.to_dict("records"):
                name = meta["image_name"]
                row = {k: meta[k] for k in ("image_name", "source", "generator")}
                row.update(label=int(meta["label"]), s=semantic[split].get(name, s_zero), s_available=name in semantic[split])
                row.update(report=semantic_text[split].get(name, ""), split=split, provenance_mode=prov_mode)
                row["f"] = f_lookup[name]
                record = provenance[name]
                effective = record["effective"] if prov_mode == "controlled" else natural_to_effective(record["natural"])
                text = effective_to_text(effective, p_tokenizer, p_token_budget)
                row.update(scenario=record["assignment"]["scenario"], available=text is not None, text=text or "")
                rows.append(row)
            split_rows[cache_key] = rows
            return rows

        def run_config_dict(run: Run) -> dict:
            cfg = run.config
            return {
                "baseline": run.name,
                "configuration_label": cfg.label,
                "seed": run.seed,
                "correction_branches": list(cfg.branches),
                "heads_per_branch": cfg.heads,
                "head_dim": 128 // cfg.heads,
                "include_null_token": cfg.use_null,
                "initialization": "block_orthogonal" if cfg.orthogonal_init else "c2_gaussian_fan_in",
                "correction_gate": "null_in_context" if cfg.use_null else "none",
                "renormalize_content_attention": False,
                "multiply_output_gate": False,
                "residual_type": "direct_context" if cfg.direct_context else "context_only_mlp",
                "branches": ["s", "f", "p"],
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "frozen_base": "sfp",
                "base_checkpoint": str(base_weights),
                "weights": str(run.weights),
                "output": str(run.output),
                "eval_steps": EVAL_STEPS,
                "save_steps": SAVE_STEPS,
                "early_stopping_patience": PATIENCE,
                "early_stopping_min_delta": MIN_DELTA,
                "checkpoint_selection": "controlled_validation_accuracy_at_0.5",
                "threshold_selection": "validation_accuracy_per_provenance_mode",
                "threshold_tie_break": "closest_to_0.5",
                "provenance_token_budget": p_token_budget,
                "scenario_ratios": list(SCENARIO_RATIOS),
                "mask_ratios": list(MASK_RATIOS),
            }

        def new_model(run: Run) -> ResidualCorrectionFusion:
            dims = {"s": s_dim, "f": F_DIM, "p": p_dim}
            torch.manual_seed(run.seed)
            base = SFPFusion(dims)
            torch.manual_seed(run.seed)
            return ResidualCorrectionFusion(base, dims, run.config, run.seed).to(device)

        @torch.inference_mode()
        def predict(model: ResidualCorrectionFusion, rows: list[dict]):
            model.eval()
            scores, base_scores, masses = [], [], []
            for start in range(0, len(rows), EVAL_BATCH_SIZE):
                features, available = batch_inputs(rows[start : start + EVAL_BATCH_SIZE], model.config.branches)
                logits, base_logits, batch_mass = model.forward_details(features, available)
                scores.append(logits.sigmoid().cpu().numpy().astype(np.float64))
                base_scores.append(base_logits.sigmoid().cpu().numpy())
                masses.append(batch_mass.cpu().numpy())
            return np.concatenate(scores), np.concatenate(base_scores), np.concatenate(masses)

        def train_rows(epoch: int, seed: int) -> list[dict]:
            rows = build_epoch(epoch, n_pairs=N_PAIRS, generators=GENERATORS, seed=seed)
            for row in rows:
                column = row["generator"] if row["label"] else "coco_image"
                key = (row["pair_id"], column)
                row.update(s=semantic["train"].get(key, s_zero), s_available=key in semantic["train"])
                row["report"] = semantic_text["train"].get(key, "")
                row["f"] = train_f[row["pair_id"], IMAGE_COLUMNS.index(column)]
                text = effective_to_text(row["effective"], p_tokenizer, p_token_budget)
                row.update(available=text is not None, text=text or "")
            return rows

        def train_run(run: Run) -> dict:
            if resume and run.weights.is_file():
                ckpt = torch.load(run.weights, map_location="cpu", weights_only=True)
                if ckpt["training"]["finished"]:
                    return ckpt
            else:
                ckpt = None

            model = new_model(run)
            model.base.load_state_dict(torch.load(base_weights, map_location="cpu", weights_only=True)["model"])
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=WEIGHT_DECAY)
            validation = read_split("validation", "controlled")

            start_epoch = start_batch = step = bad_checks = seen = 0
            total_loss, stopping_accuracy, history, best = 0.0, -1.0, [], None
            if ckpt is not None:
                state = ckpt["training"]
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                start_epoch, start_batch, step = state["next_epoch"], state["next_batch"], state["step"]
                total_loss, seen, history = state["total_loss"], state["seen"], state["history"]
                stopping_accuracy, bad_checks = state["stopping_accuracy"], state["bad_checks"]
                best = {key: ckpt[key] for key in ("model", "step", "epoch", "validation_accuracy")}
                del ckpt, state

            def snapshot():
                return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

            def assess(epoch: int) -> bool:
                nonlocal best, total_loss, seen, stopping_accuracy, bad_checks
                scores, _, _ = predict(model, validation)
                metrics = metrics_for(validation, scores)
                accuracy = float(metrics["accuracy"])
                loss = total_loss / seen if seen else None
                history.append({"step": step, "epoch": epoch, "loss": loss, "validation_accuracy": accuracy, "validation_roc_auc": float(metrics["roc_auc"])})
                write_json(run.output / "training_history.json", history)
                improved = best is None or accuracy > best["validation_accuracy"]
                if improved:
                    best = {"model": snapshot(), "step": step, "epoch": epoch, "validation_accuracy": accuracy}
                if accuracy > stopping_accuracy + MIN_DELTA:
                    stopping_accuracy, bad_checks = accuracy, 0
                else:
                    bad_checks += 1
                loss_text = f"{loss:.4f}" if loss is not None else "—"
                print(f"Step {step} · loss={loss_text} · val_acc={accuracy:.4f}")
                total_loss, seen = 0.0, 0
                return improved

            def persist(next_epoch: int, next_batch: int, finished: bool) -> dict:
                payload = {
                    **best,
                    "run_config": run_config_dict(run),
                    "training": {
                        "model": snapshot(),
                        "optimizer": optimizer.state_dict(),
                        "next_epoch": next_epoch,
                        "next_batch": next_batch,
                        "step": step,
                        "history": history,
                        "bad_checks": bad_checks,
                        "stopping_accuracy": stopping_accuracy,
                        "total_loss": total_loss,
                        "seen": seen,
                        "finished": finished,
                    },
                }
                atomic_torch_save(payload, run.weights)
                return payload

            if best is None:
                assess(0)
                persist(0, 0, False)

            for epoch in range(start_epoch, EPOCHS):
                rows = train_rows(epoch, run.seed)
                generator = torch.Generator().manual_seed(run.seed + epoch)
                order = torch.randperm(len(rows), generator=generator).tolist()
                batches = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
                first = start_batch if epoch == start_epoch else 0
                for index in tqdm(range(first, batches), initial=first, total=batches, desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch"):
                    batch = [rows[i] for i in order[index * BATCH_SIZE : (index + 1) * BATCH_SIZE]]
                    features, available = batch_inputs(batch, run.config.branches)
                    labels = torch.tensor([row["label"] for row in batch], dtype=torch.float32, device=device)

                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.binary_cross_entropy_with_logits(model(features, available), labels)
                    loss.backward()
                    optimizer.step()

                    step += 1
                    total_loss += float(loss.detach()) * len(batch)
                    seen += len(batch)
                    next_epoch, next_batch = (epoch + 1, 0) if index + 1 == batches else (epoch, index + 1)
                    final = next_epoch == EPOCHS
                    improved = assess(epoch + 1) if step % EVAL_STEPS == 0 or final else False
                    if bad_checks >= PATIENCE or final:
                        return persist(next_epoch, next_batch, True)
                    if step % SAVE_STEPS == 0 or improved:
                        persist(next_epoch, next_batch, False)

        def summarize_attention(rows, base_scores, content_mass, config: CorrectionConfig) -> list[dict]:
            base_correct = (base_scores >= 0.5) == np.asarray([row["label"] for row in rows])
            summaries = []
            for branch_index, branch in enumerate(config.branches):
                field = "s_available" if branch == "s" else "available"
                avail = np.asarray([row[field] for row in rows], dtype=bool)
                for head in range(config.heads):
                    for correct in (True, False):
                        mask = avail & (base_correct == correct)
                        if mask.any():
                            values = content_mass[mask, branch_index, head]
                            summaries.append(
                                {
                                    "branch": branch,
                                    "head": head,
                                    "base_correct": correct,
                                    "n": int(mask.sum()),
                                    "mean_gate": float(values.mean()),
                                    "gate_mode": "null_in_context" if config.use_null else "none",
                                    "mean_null": float((1 - values).mean()) if config.use_null else None,
                                }
                            )
            return summaries

        def rc_report(rows, scores, prov_mode: str, threshold: float) -> dict:
            scores_arr = np.asarray(scores)
            result: dict[str, object] = {"overall": metrics_for(rows, scores_arr, threshold), "by_generator": {}, "by_real_source": {}}
            for generator in sorted({r["generator"] for r in rows if r["label"] == 1}):
                ids = [i for i, r in enumerate(rows) if r["label"] == 1 and r["generator"] == generator]
                result["by_generator"][generator] = {"n": len(ids), "ai_recall": float((scores_arr[ids] >= threshold).mean())}
            for source in sorted({r["source"] for r in rows if r["label"] == 0}):
                ids = [i for i, r in enumerate(rows) if r["label"] == 0 and r["source"] == source]
                result["by_real_source"][source] = {"n": len(ids), "false_positive_rate": float((scores_arr[ids] >= threshold).mean())}
            key = "by_scenario" if prov_mode == "controlled" else "by_availability"
            groups = SCENARIOS if prov_mode == "controlled" else (False, True)
            field = "scenario" if prov_mode == "controlled" else "available"
            result[key] = {}
            for group in groups:
                ids = [i for i, row in enumerate(rows) if row[field] == group]
                if ids:
                    group_rows, group_scores = [rows[i] for i in ids], scores_arr[ids]
                    group_metrics = metrics_for(group_rows, group_scores, threshold)
                    group_metrics["accuracy_at_0_5"] = float(((group_scores >= 0.5) == [row["label"] for row in group_rows]).mean())
                    result[key][str(group)] = group_metrics
            return result

        def save_run_evaluation(run: Run, ckpt: dict) -> None:
            fusion = new_model(run)
            fusion.load_state_dict(ckpt["model"])
            fusion.eval()
            val_preds = {m: predict(fusion, read_split("validation", m)) for m in PROVENANCE_MODES}
            ckpt["thresholds"] = {m: select_validation_threshold(read_split("validation", m), val_preds[m][0]) for m in PROVENANCE_MODES}
            ckpt["run_config"] = run_config_dict(run)
            atomic_torch_save(ckpt, run.weights)
            write_json(run.output / "run_config.json", run_config_dict(run))
            results = {}
            for split in splits:
                for prov_mode in PROVENANCE_MODES:
                    rows = read_split(split, prov_mode)
                    pred = val_preds[prov_mode] if split == "validation" else predict(fusion, rows)
                    scores, base_scores, content_mass = pred
                    threshold = ckpt["thresholds"][prov_mode]
                    res = rc_report(rows, scores, prov_mode, threshold)
                    res["overall"]["accuracy_at_0_5"] = metrics_for(rows, scores)["accuracy"]
                    res["base_overall"] = metrics_for(rows, base_scores)
                    res.update(threshold=float(threshold), base_threshold=0.5, checkpoint_step=ckpt["step"], checkpoint_epoch=ckpt["epoch"], mode=prov_mode)
                    labels_arr = np.asarray([row["label"] for row in rows])
                    before = (base_scores >= 0.5) == labels_arr
                    after = (scores >= threshold) == labels_arr
                    rescued, regressed = int((~before & after).sum()), int((before & ~after).sum())
                    res["correction_summary"] = {"rescued": rescued, "regressed": regressed, "net_correct": rescued - regressed}
                    res["gate_summary"] = summarize_attention(rows, base_scores, content_mass, run.config)
                    prefix = split if prov_mode == "controlled" else f"{split}_raw"
                    write_json(run.output / f"{prefix}_metrics.json", res)

                    frame = pd.DataFrame([{k: row[k] for k in ("image_name", "label", "source", "generator", "scenario", "s_available", "available")} for row in rows])
                    frame["score"] = np.asarray(scores, dtype=np.float64)
                    frame["prediction"] = (scores >= threshold).astype(int)
                    frame["base_score"] = np.asarray(base_scores, dtype=np.float64)
                    frame["base_prediction"] = (base_scores >= 0.5).astype(int)
                    for branch_index, branch in enumerate(run.config.branches):
                        for head in range(run.config.heads):
                            frame[f"gate_{branch}_{head}"] = content_mass[:, branch_index, head]
                    frame.to_csv(run.output / f"{prefix}_predictions.csv", index=False)
                    frame[frame.label.eq(1)].groupby("generator").agg(n=("image_name", "size"), ai_recall=("prediction", "mean")).to_csv(run.output / f"{prefix}_per_generator.csv")
                    frame[frame.label.eq(0)].groupby("source").agg(n=("image_name", "size"), false_positive_rate=("prediction", "mean")).to_csv(run.output / f"{prefix}_per_real_source.csv")
                    results[split, prov_mode] = res

            metrics_df = pd.DataFrame([{"split": split, "mode": m, "threshold": res["threshold"], **res["overall"]} for (split, m), res in results.items()]).drop(columns="confusion_matrix")
            pd.DataFrame([{"split": split, "mode": m, **gate} for (split, m), res in results.items() for gate in res["gate_summary"]]).to_csv(run.output / "gate_summary.csv", index=False)
            write_csv(run.output / "metrics.csv", metrics_df)

        for run in pending:
            run.output.mkdir(parents=True, exist_ok=True)
            run.weights.parent.mkdir(parents=True, exist_ok=True)
            print(f"{len(completed) + 1}/{len(runs)} · {run.config.label} · seed {run.seed}")
            if mode == "eval":
                if not run.weights.is_file():
                    raise FileNotFoundError(f"Checkpoint not found for evaluation: {run.weights}")
                ckpt = torch.load(run.weights, map_location="cpu", weights_only=True)
            else:
                ckpt = train_run(run)
            save_run_evaluation(run, ckpt)
            del ckpt
            completed[run.name, run.seed] = read_test_metrics(run)

    print(f"Completed {len(completed)}/{len(runs)} run(s).")
    if not completed:
        if mode == "summary":
            missing_paths = ", ".join(str(r.output / "metrics.csv") for r in pending[:3])
            print(f"No evaluated metrics.csv found ({missing_paths}). Run with --mode eval (if weights exist) or --mode train first.")
        return
    all_results = pd.concat(completed.values(), ignore_index=True)
    metric_keys = ["mode", "threshold_rule", "metric"]
    config_keys = ["configuration", "configuration_label"]
    summary = all_results.groupby([*config_keys, *metric_keys], sort=False)["value"].agg(n_seeds="count", mean="mean", std="std").reset_index()
    summary_out.mkdir(parents=True, exist_ok=True)
    write_csv(summary_out / "test_metrics_by_seed.csv", all_results)
    write_csv(summary_out / "test_metrics_mean_std.csv", summary)

    if is_ablation:
        match_keys = ["seed", *metric_keys]
        full_scores = all_results.loc[all_results.configuration == "full", [*match_keys, "value"]].rename(columns={"value": "full_value"})
        ablations = all_results.loc[all_results.configuration != "full"]
        paired = ablations.merge(full_scores, on=match_keys)
        paired["ablation_minus_full"] = paired["value"] - paired["full_value"]
        paired = paired[[*match_keys, "configuration", "ablation_minus_full", "configuration_label"]]
        write_csv(summary_out / "paired_deltas_by_seed.csv", paired)
        delta_summary = (
            paired.groupby([*config_keys, *metric_keys], sort=False)["ablation_minus_full"]
            .agg(
                n_seeds="count",
                mean="mean",
                std="std",
                wins=lambda v: (v > 1e-12).sum(),
                ties=lambda v: (v.abs() <= 1e-12).sum(),
                losses=lambda v: (v < -1e-12).sum(),
            )
            .reset_index()
        )
        write_csv(summary_out / "paired_deltas_mean_std.csv", delta_summary)
        accuracy = summary[summary.metric == "accuracy"].copy()
        accuracy[["mean", "std"]] *= 100
        display_table(accuracy.rename(columns={"mean": "mean_percent", "std": "std_percentage_points"}))
        display_table(summary[summary.metric == "roc_auc"])
    else:
        display_table(all_results[["mode", "threshold_rule", "threshold", "metric", "value"]])
