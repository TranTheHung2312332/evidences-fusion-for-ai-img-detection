from __future__ import annotations

import csv
import json
import random
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from tqdm.auto import tqdm
from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

from src.common import atomic_torch_save, write_csv, write_json
from src.metrics import breakdown_report, select_validation_threshold
from src.provenance import (
    GENERATORS,
    IMAGE_COLUMNS,
    build_epoch,
    effective_to_text,
    natural_to_effective,
)

SRS_NAMES = [
    "srs_orig_low_mean",
    "srs_orig_low_std",
    "srs_orig_high_mean",
    "srs_orig_high_std",
    "srs_low_high_mean",
    "srs_low_high_std",
]
COALITIONS = ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
COALITION_NAMES = ("S", "F", "P", "SF", "SP", "FP", "SFP")
DEFAULT_MODEL_ID = "answerdotai/ModernBERT-base"
DEFAULT_MODEL_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
DEFAULT_INSTRUCTION = (
    "Represent semantic, forensic, and provenance evidence for image authenticity classification."
)


def configure_determinism(sdpa_backend: str = "auto") -> torch.dtype:
    """Configure deterministic CUDA/CUBLAS behavior and return preferred autocast dtype."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.enable_flash_sdp(sdpa_backend == "auto")
    torch.backends.cuda.enable_mem_efficient_sdp(sdpa_backend == "auto")
    torch.backends.cuda.enable_math_sdp(True)
    return dtype


def cpu_state(model: nn.Module) -> dict:
    if hasattr(model, "trainable_state"):
        return model.trainable_state()
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def restore_model(model: nn.Module, state: dict) -> None:
    if hasattr(model, "load_trainable_state"):
        model.load_trainable_state(state)
    else:
        model.load_state_dict(state)


def rng_state() -> dict:
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (state[0], torch.tensor(state[1].astype(np.int64)), *state[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    name, values, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, values.numpy().astype(np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def forensic_text(logit: float, srs) -> str:
    """Format SPAI logit, probability score, and SRS statistics into a text block."""
    logit = float(logit)
    srs = np.asarray(srs, dtype=np.float32)
    score = float(np.exp(-np.logaddexp(0.0, -logit)))
    lines = ["[FORENSIC]", f"SPAI logit: {logit:.8g}.", f"SPAI score: {score:.8g}."]
    lines.extend(f"{name}: {float(value):.8g}." for name, value in zip(SRS_NAMES, srs))
    return "\n".join(lines)


def coalition_texts(report: str | None, forensic: str, effective: dict, tokenizer, token_budget: int) -> list[str | None]:
    """Construct the 7 coalition strings `(S, F, P, SF, SP, FP, SFP)` for one sample."""
    parts = ("[SEMANTIC]\n" + report if report is not None else None, forensic, effective_to_text(effective, tokenizer, token_budget))
    return [
        "\n\n".join(parts[i] for i in members) if all(parts[i] is not None for i in members) else None
        for members in COALITIONS
    ]


def read_semantics(data_dir: Path, split: str) -> dict:
    """Load semantic reports dictionary for `train`, `validation`, or `test`."""
    folder = data_dir / "features" / "s" / split
    reports = {}
    with (folder / "reports.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                key = (record["pair_id"], record["image_column"]) if split == "train" else record["image_name"]
                reports[key] = record["report"]
    return reports


def read_train_forensic_texts(data_dir: Path, n_pairs: int = 10017) -> dict:
    """Load training forensic text blocks from chunked `.npz` caches."""
    folder = data_dir / "features" / "f" / "train"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    forensic = {}
    chunk_pairs = manifest["chunk_pairs"]
    for start in tqdm(range(0, n_pairs, chunk_pairs), desc="Read F train", unit="chunk"):
        path = folder / "chunks" / f"{start:05d}.npz"
        with np.load(path, allow_pickle=False) as data:
            if "srs_summary" not in data:
                raise ValueError(f"{path} has no SRS. Rebuild with f_baseline.py --split train.")
            features, srs = data["features"], data["srs_summary"]
            ids = data["pair_ids"]
        count = min(chunk_pairs, n_pairs - start)
        for i, pair_id in enumerate(ids[:count]):
            for j, column in enumerate(IMAGE_COLUMNS):
                forensic[int(pair_id), column] = forensic_text(features[i, j, -1], srs[i, j])
    return forensic


def read_coalition_split(data_dir: Path, split: str, mode: str, tokenizer, token_budget: int) -> list[dict]:
    """Read validation/test split with `texts` for all 7 coalitions."""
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
        logits, srs = data["logits"], data["srs_summary"]

    forensic = {
        name: forensic_text(logits[index], srs[index])
        for index, name in enumerate(names)
    }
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
        item["texts"] = coalition_texts(semantic.get(name), forensic[name], effective, tokenizer, token_budget)
        item["available"] = item["texts"][2] is not None
        rows.append(item)
    return rows


def save_report(output: Path, split: str, mode: str, rows: list[dict], scores, checkpoint: dict, selected_threshold: float, score_prefix: str) -> dict:
    """Write split metrics, selected-threshold metrics, predictions, and subgroup CSVs."""
    prefix = split if mode == "controlled" else f"{split}_raw"
    result = breakdown_report(rows, scores, mode, 0.5)
    write_json(output / f"{prefix}_metrics.json", result)
    selected = breakdown_report(rows, scores, mode, selected_threshold)
    selected.update(
        mode=mode,
        threshold=selected_threshold,
        threshold_source="validation_controlled_accuracy",
        checkpoint_epoch=checkpoint["epoch"],
        checkpoint_step=checkpoint["step"],
    )
    write_json(output / f"{prefix}_selected_threshold_metrics.json", selected)
    keys = (
        ("image_name", "label", "source", "generator", "scenario")
        if mode == "controlled"
        else ("image_name", "label", "source", "generator", "available")
    )
    score_key, pred_key = f"{score_prefix}_score", f"{score_prefix}_pred"
    frame = pd.DataFrame(
        [
            {key: row[key] for key in keys}
            | {
                score_key: float(score),
                pred_key: int(score >= 0.5),
                f"{score_prefix}_pred_selected": int(score >= selected_threshold),
            }
            for row, score in zip(rows, scores)
        ]
    )
    write_csv(output / f"{prefix}_predictions.csv", frame)
    generators = frame.loc[frame.label.eq(1)].groupby("generator").agg(n=("image_name", "size"), ai_recall=(pred_key, "mean"))
    sources = frame.loc[frame.label.eq(0)].groupby("source").agg(n=("image_name", "size"), false_positive_rate=(pred_key, "mean"))
    write_csv(output / f"{prefix}_per_generator.csv", generators, index=True)
    write_csv(output / f"{prefix}_per_real_source.csv", sources, index=True)
    return result["overall"]


def evaluate_all(model, checkpoint: dict, validation: list[dict], predict_split, *, read_split, output: Path, score_prefix: str) -> None:
    """Select threshold on controlled validation and evaluate validation + test (controlled & raw)."""
    scores = predict_split(model, "validation", "controlled", validation)
    selected_threshold = select_validation_threshold(validation, scores)
    write_json(
        output / "validation_threshold.json",
        {
            "threshold": selected_threshold,
            "source": "validation_controlled",
            "objective": "accuracy",
            "checkpoint_step": checkpoint["step"],
        },
    )
    print(f"Best step={checkpoint['step']}, validation threshold={selected_threshold:.6f}")
    for split in ("validation", "test"):
        for mode in ("controlled", "raw"):
            if split == "validation" and mode == "controlled":
                rows, values = validation, scores
            else:
                rows = read_split(split, mode)
                values = predict_split(model, split, mode, rows)
            metrics = save_report(output, split, mode, rows, values, checkpoint, selected_threshold, score_prefix)
            if split == "test":
                auc = metrics.get("roc_auc", float("nan"))
                print(f"Test {mode} · acc={metrics['accuracy']:.4f} · AUC={auc:.4f}")


class TokenBatchEncoder:
    """LRU-cached ModernBERT token encoder with optional chunked attention."""

    def __init__(
        self,
        backbone,
        tokenizer,
        instruction: str,
        device: torch.device,
        dtype: torch.dtype,
        *,
        max_length: int = 16384,
        encode_batch_size: int = 1,
        encode_token_budget: int = 32768,
        token_cache_mb: int = 256,
        attention_query_chunk: int | None = 128,
    ):
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.instruction = instruction
        self.device = device
        self.dtype = dtype
        self.embed_dim = backbone.config.hidden_size
        self.max_length = max_length
        self.encode_batch_size = encode_batch_size
        self.encode_token_budget = encode_token_budget
        self.token_cache_mb = token_cache_mb
        self.attention_query_chunk = attention_query_chunk
        self.cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.cache_bytes = 0

    def _put(self, key: str, hidden: torch.Tensor) -> None:
        size = hidden.numel() * hidden.element_size()
        limit = self.token_cache_mb * 1024 * 1024
        if size > limit:
            return
        if key in self.cache:
            prev = self.cache.pop(key)
            self.cache_bytes -= prev.numel() * prev.element_size()
        while self.cache and self.cache_bytes + size > limit:
            _, prev = self.cache.popitem(last=False)
            self.cache_bytes -= prev.numel() * prev.element_size()
        self.cache[key] = hidden
        self.cache_bytes += size

    @torch.no_grad()
    def _encode_tokens(self, tokens: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.attention_query_chunk is None:
            return self.backbone(**tokens).last_hidden_state
        ids = tokens["input_ids"]
        valid = tokens["attention_mask"].bool()
        positions = torch.arange(ids.shape[1], device=ids.device)
        hidden = self.backbone.embeddings(input_ids=ids)
        for layer in self.backbone.layers:
            attention = layer.attn
            normalized = layer.attn_norm(hidden)
            qkv = attention.Wqkv(normalized).view(len(ids), -1, 3, attention.num_heads, attention.head_dim)
            cos, sin = attention.rotary_emb(qkv, position_ids=positions.unsqueeze(0))
            query, key, value = qkv.transpose(3, 1).unbind(dim=2)
            query, key = apply_rotary_pos_emb(query, key, cos, sin)
            output = torch.empty_like(query)
            for start in range(0, ids.shape[1], self.attention_query_chunk):
                end = min(start + self.attention_query_chunk, ids.shape[1])
                left, right = 0, ids.shape[1]
                if attention.local_attention != (-1, -1):
                    left = max(0, start - attention.local_attention[0])
                    right = min(ids.shape[1], end + attention.local_attention[1])
                allowed = valid[:, None, None, left:right]
                if attention.local_attention != (-1, -1):
                    distance = positions[start:end, None] - positions[None, left:right]
                    window = (distance <= attention.local_attention[0]) & (distance >= -attention.local_attention[1])
                    allowed = allowed & window[None, None]
                bias = torch.zeros(allowed.shape, dtype=query.dtype, device=ids.device)
                bias.masked_fill_(~allowed, torch.finfo(query.dtype).min)
                output[:, :, start:end] = nn.functional.scaled_dot_product_attention(
                    query[:, :, start:end], key[:, :, left:right], value[:, :, left:right], attn_mask=bias, dropout_p=0.0
                )
            attended = output.transpose(1, 2).contiguous().view(len(ids), -1, attention.all_head_size)
            hidden = hidden + attention.out_drop(attention.Wo(attended))
            hidden = hidden + layer.mlp(layer.mlp_norm(hidden))
        return self.backbone.final_norm(hidden)

    def batches(self, texts: list[str]):
        prompts = [f"Instruct: {self.instruction}\nQuery: {text}" for text in texts]
        inputs = self.tokenizer(prompts, padding=False, truncation=False)
        lengths = [len(ids) for ids in inputs["input_ids"]]
        if lengths and max(lengths) > self.max_length:
            raise ValueError(f"Input exceeds {self.max_length} tokens; no truncation allowed.")
        groups, group, width = [], [], 0
        for i in sorted(range(len(texts)), key=lambda idx: (lengths[idx], idx)):
            new_width = max(width, lengths[i])
            if group and (len(group) >= self.encode_batch_size or (len(group) + 1) * new_width > self.encode_token_budget):
                groups.append(group)
                group, width = [], 0
            group.append(i)
            width = max(width, lengths[i])
        if group:
            groups.append(group)
        for indices in groups:
            lookup, missing = {}, {}
            for i in indices:
                key = texts[i]
                if key in self.cache:
                    lookup[key] = self.cache[key]
                    self.cache.move_to_end(key)
                else:
                    missing[key] = i
            if missing:
                ids = list(missing.values())
                batch = self.tokenizer.pad(
                    {"input_ids": [inputs["input_ids"][i] for i in ids], "attention_mask": [inputs["attention_mask"][i] for i in ids]},
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                self.backbone.eval()
                with torch.no_grad():
                    hidden = self._encode_tokens(batch)
                for j, key in enumerate(missing):
                    value = hidden[j, : lengths[ids[j]]].detach().cpu().clone()
                    lookup[key] = value
                    self._put(key, value)
                del hidden, batch
            width = max(lengths[i] for i in indices)
            hidden = torch.zeros(len(indices), width, self.embed_dim, dtype=self.dtype, device=self.device)
            mask = torch.zeros(len(indices), width, dtype=torch.bool, device=self.device)
            for j, i in enumerate(indices):
                hidden[j, : lengths[i]] = lookup[texts[i]].to(self.device)
                mask[j, : lengths[i]] = True
            yield indices, hidden, mask


class TokenPooler(nn.Module):
    """Single-query learned attention pooling with L2 normalization."""

    def __init__(self, embed_dim: int, pool_dim: int = 128):
        super().__init__()
        self.pool_dim = pool_dim
        self.query = nn.Parameter(torch.empty(pool_dim))
        nn.init.normal_(self.query, std=0.02)
        self.key = nn.Linear(embed_dim, pool_dim, bias=False)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = hidden.float()
        scores = (self.key(hidden) * self.query).sum(-1) / self.pool_dim**0.5
        weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        vector = (weights.unsqueeze(-1) * hidden.masked_fill(~mask.unsqueeze(-1), 0)).sum(1)
        return nn.functional.normalize(vector, dim=-1, eps=1e-08)


class SelfAttentionBlock(nn.Module):
    def __init__(self, head_dim: int = 128, reasoner_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(head_dim, reasoner_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(head_dim, eps=1e-12)
        self.ffn = nn.Sequential(nn.Linear(head_dim, 4 * head_dim), nn.GELU(), nn.Linear(4 * head_dim, head_dim))
        self.output_norm = nn.LayerNorm(head_dim, eps=1e-12)

    def forward(self, sequence: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        update, _ = self.attention(sequence, sequence, sequence, key_padding_mask=~valid, need_weights=False)
        sequence = self.attention_norm(sequence + self.dropout(update))
        sequence = self.output_norm(sequence + self.dropout(self.ffn(sequence)))
        return sequence.masked_fill(~valid.unsqueeze(-1), 0.0)


class CoalitionSelfAttentionHead(nn.Module):
    """Self-attention coalition reasoner over 7 pooled embeddings (used by SCSA and RCSA)."""

    def __init__(
        self,
        embed_dim: int,
        head_dim: int = 128,
        projection_hidden_dim: int = 256,
        reasoner_layers: int = 2,
        reasoner_heads: int = 4,
        dropout: float = 0.1,
        readout_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.readout_norm_eps = readout_norm_eps
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, projection_hidden_dim),
            nn.GELU(),
            nn.Linear(projection_hidden_dim, head_dim),
        )
        self.type_embedding = nn.Parameter(torch.empty(len(COALITIONS), head_dim))
        self.dec = nn.Parameter(torch.empty(1, 1, head_dim))
        nn.init.normal_(self.type_embedding, std=0.02)
        nn.init.normal_(self.dec, std=0.02)
        self.input_norm = nn.LayerNorm(head_dim, eps=1e-12)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SelfAttentionBlock(head_dim, reasoner_heads, dropout) for _ in range(reasoner_layers)])
        self.pooler = nn.Sequential(nn.Linear(head_dim, head_dim), nn.Tanh())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_dim, 1))

    def forward(self, embeddings: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        projected = self.projection(embeddings)
        projected = projected.masked_fill(~valid.unsqueeze(-1), 0.0)
        projected = nn.functional.normalize(projected, p=2, dim=-1, eps=self.readout_norm_eps)
        tokens = projected + self.type_embedding.unsqueeze(0)
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
        dec = self.dec.expand(embeddings.shape[0], -1, -1)
        sequence = torch.cat((dec, tokens), dim=1)
        sequence_valid = torch.cat((torch.ones(valid.shape[0], 1, dtype=torch.bool, device=valid.device), valid), dim=1)
        sequence = self.input_dropout(self.input_norm(sequence))
        sequence = sequence.masked_fill(~sequence_valid.unsqueeze(-1), 0.0)
        for block in self.blocks:
            sequence = block(sequence, sequence_valid)
        return self.classifier(self.pooler(sequence[:, 0])).squeeze(-1)


class RoutedDECBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        active = valid.any(dim=1).nonzero(as_tuple=True)[0]
        if active.numel():
            keys = self.key_norm(tokens[active])
            update, _ = self.attention(
                self.query_norm(query[active]),
                keys,
                keys,
                key_padding_mask=~valid[active],
                need_weights=False,
            )
            query = query.index_copy(0, active, query[active] + self.dropout(update))
        return query + self.dropout(self.ffn(self.ffn_norm(query)))


class RoutedCoalitionHead(nn.Module):
    def __init__(self, embed_dim: int, num_tokens: int, dim: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.projection = nn.Linear(embed_dim, dim)
        self.type_embedding = nn.Parameter(torch.empty(num_tokens, dim))
        self.dec = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.type_embedding, std=0.02)
        nn.init.normal_(self.dec, std=0.02)
        self.blocks = nn.ModuleList([RoutedDECBlock(dim, heads, dropout) for _ in range(layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, embeddings: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        tokens = self.projection(embeddings.float()) + self.type_embedding.unsqueeze(0)
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
        query = self.dec.expand(len(embeddings), -1, -1)
        for block in self.blocks:
            query = block(query, tokens, valid)
        return self.classifier(query[:, 0]).squeeze(-1)


def make_coalition_routing_table() -> torch.Tensor:
    """12-group routing table for 3 evidence branches and 7 coalitions."""
    table = torch.zeros(12, 12, dtype=torch.bool)
    table[0, 0] = True
    for branch in range(3):
        group, pool = branch + 1, branch + 4
        table[group, [0, group, pool]] = True
        table[pool, [0, group, pool]] = True
    for pool, members in zip((7, 8, 9), COALITIONS[3:6]):
        table[pool, [0, pool]] = True
        for member in members:
            table[pool, [member + 1, member + 4]] = True
    table[10, :11] = True
    table[11, 11] = True
    return table


def allowed_attention(groups: torch.Tensor, valid: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    allowed = table[groups.unsqueeze(-1), groups.unsqueeze(-2)]
    allowed = allowed & valid.unsqueeze(-1) & valid.unsqueeze(-2)
    identity = torch.eye(groups.shape[1], dtype=torch.bool, device=groups.device)
    allowed = allowed | (~valid).unsqueeze(-1) & identity.unsqueeze(0)
    return allowed.unsqueeze(1)


class RoutedInputBuilder:
    """Packs instruction, branch texts, and learnable pool token slots for routed ModernBERT attention."""

    def __init__(self, tokenizer, instruction: str, max_length: int = 4096, cache_capacity: int = 1024):
        self.tokenizer = tokenizer
        self.instruction = instruction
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
        ids = list(self.instruction_ids)
        groups = [0] * len(ids)
        valid = [True] * len(ids)
        pool_ids = [-1] * len(ids)
        for branch, text in enumerate(parts):
            if text is None:
                continue
            tokens = self._tokenize("\n\n" + text)
            ids.extend(tokens)
            groups.extend([branch + 1] * len(tokens))
            valid.extend([True] * len(tokens))
            pool_ids.extend([-1] * len(tokens))
        pool_valid = [all(available[i] for i in members) for members in COALITIONS]
        positions = []
        for j, is_valid in enumerate(pool_valid):
            positions.append(len(ids))
            ids.append(self.tokenizer.pad_token_id)
            groups.append(j + 4 if is_valid else 11)
            valid.append(is_valid)
            pool_ids.append(j if is_valid else -1)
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
            "groups": torch.full((len(layouts), width), 11, dtype=torch.long),
            "valid": torch.zeros(len(layouts), width, dtype=torch.bool),
            "pool_ids": torch.full((len(layouts), width), -1, dtype=torch.long),
            "pool_positions": torch.stack([item["pool_positions"] for item in layouts]),
            "pool_valid": torch.stack([item["pool_valid"] for item in layouts]),
        }
        for i, item in enumerate(layouts):
            length = len(item["input_ids"])
            for name in ("input_ids", "groups", "valid", "pool_ids"):
                result[name][i, :length] = item[name]
        return {name: value.to(device) for name, value in result.items()} if device is not None else result


def micro_batches(parts: list[tuple], builder, micro_batch_size: int = 1, micro_token_budget: int = 4096):
    group, width = [], 0
    for index, item in enumerate(parts):
        length = len(builder.layout(item)["input_ids"])
        new_width = max(width, length)
        if group and (len(group) >= micro_batch_size or (len(group) + 1) * new_width > micro_token_budget):
            yield group
            group, width = [], 0
        group.append(index)
        width = max(width, length)
    if group:
        yield group


def fit_tef(
    model_factory,
    backward_batch,
    validate,
    validation: list[dict],
    run: dict,
    out: Path,
    weights_path: Path,
    epochs: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
    batch_size: int = 16,
    eval_steps: int = 100,
    save_steps: int = 10,
    patience: int = 5,
    min_delta: float = 0.0001,
    weight_decay: float = 0.01,
    resume: bool = True,
    extra: dict | None = None,
    grad_clip: float | None = None,
    use_scaler: bool = False,
    last_weights_path: Path | None = None,
    n_pairs: int = 10017,
    generators: tuple[str, ...] = GENERATORS,
):
    """Shared step-based training loop for ModernBERT TEF experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = model_factory().to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=run["lr"], weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler and dtype == torch.float16)

    history, step, bad_checks = [], 0, 0
    best_accuracy = stopping_accuracy = float("-inf")
    start_epoch = start_batch = 0
    total_loss, seen, best = 0.0, 0, None
    extra = extra or {}

    resume_source = last_weights_path if last_weights_path is not None else weights_path
    if resume and Path(resume_source).is_file():
        last = torch.load(resume_source, map_location="cpu", weights_only=True)
        if last["run_config"]["stage"] == run["stage"]:
            state = last["training"] if "training" in last else last
            restore_model(model, state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            history, step, bad_checks = state["history"], state["step"], state["bad_checks"]
            best_accuracy, stopping_accuracy = state["best_accuracy"], state["stopping_accuracy"]
            start_epoch, start_batch = state["next_epoch"], state["next_batch"]
            total_loss, seen = state["total_loss"], state["seen"]
            if last_weights_path is not None and last.get("best_checkpoint") is not None:
                best = last["best_checkpoint"]
            elif last.get("model") is not None:
                best = {
                    key: last[key]
                    for key in ("model", "run_config", "step", "epoch", "validation_controlled_accuracy")
                }
                best.update(extra)
            restore_rng(state["rng"])
            if state.get("finished") and best is not None:
                restore_model(model, best["model"])
                return model.eval(), best

    write_json(out / "run_config.json", run)

    def assess(epoch: int, loss: float):
        nonlocal best, best_accuracy, stopping_accuracy, bad_checks
        scores = np.asarray(validate(model))
        labels = np.array([row["label"] for row in validation])
        accuracy = float(np.mean((scores >= 0.5) == labels))
        history.append(
            {
                "step": step,
                "epoch": epoch,
                "loss": loss,
                "validation_controlled_accuracy": accuracy,
                "validation_controlled_roc_auc": float(roc_auc_score(labels, scores)),
            }
        )
        write_json(out / "training_history.json", history)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best = {
                "model": cpu_state(model),
                "run_config": run,
                "step": step,
                "epoch": epoch,
                "validation_controlled_accuracy": accuracy,
                **extra,
            }
            if last_weights_path is not None:
                atomic_torch_save(best, weights_path)
        if accuracy > stopping_accuracy + min_delta:
            stopping_accuracy, bad_checks = accuracy, 0
        else:
            bad_checks += 1
        print(f"{run['stage']} step {step}: loss={loss:.4f}, val_acc={accuracy:.4f}")

    def persist(next_epoch: int, next_batch: int, finished: bool = False):
        selected = best or {
            "model": None,
            "run_config": run,
            "step": 0,
            "epoch": 0,
            "validation_controlled_accuracy": None,
            **extra,
        }
        state = {
            "model": cpu_state(model),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "step": step,
            "bad_checks": bad_checks,
            "best_accuracy": best_accuracy,
            "stopping_accuracy": stopping_accuracy,
            "next_epoch": next_epoch,
            "next_batch": next_batch,
            "total_loss": total_loss,
            "seen": seen,
            "rng": rng_state(),
            "finished": finished,
        }
        if last_weights_path is not None:
            atomic_torch_save({"best_checkpoint": best, "run_config": run, **state, **extra}, last_weights_path)
        else:
            atomic_torch_save({**selected, "training": state}, weights_path)

    persist(start_epoch, start_batch, False)
    stop = bad_checks >= patience
    for epoch in range(start_epoch, epochs):
        if stop:
            break
        rows = build_epoch(epoch, n_pairs=n_pairs, generators=generators, seed=seed)
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        batches = (len(rows) + batch_size - 1) // batch_size
        first = start_batch if epoch == start_epoch else 0
        for index in tqdm(range(first, batches), initial=first, total=batches, desc=f"{run['stage']} {epoch + 1}/{epochs}", unit="batch"):
            batch = [rows[i] for i in order[index * batch_size : (index + 1) * batch_size]]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = backward_batch(model, batch, epoch, scaler)
            if not np.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            scaler.unscale_(optimizer)
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(parameters, grad_clip)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            total_loss += loss * len(batch)
            seen += len(batch)
            next_epoch, next_batch = epoch, index + 1
            if next_batch == batches:
                next_epoch, next_batch = epoch + 1, 0
            final_update = next_epoch == epochs and next_batch == 0
            if step % eval_steps == 0 or final_update:
                assess(epoch + 1, total_loss / seen)
                total_loss, seen = 0.0, 0
                stop = bad_checks >= patience
            finished = stop or final_update
            if step % save_steps == 0 or step % eval_steps == 0 or next_batch == 0 or finished:
                persist(next_epoch, next_batch, finished)
            if stop:
                break

    restore_model(model, best["model"])
    return model.eval(), best
