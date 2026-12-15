"""Separate Coalition Cross-Attention (SCCA) two-stage baseline."""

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

from src.common import (
    atomic_torch_save,
    get_device,
    resolve_data_dir,
    resolve_experiments_dir,
    resolve_root,
    resolve_weight_dir,
    seed_all,
    write_json,
)
from src.metrics import breakdown_report
from src.provenance import GENERATORS, MASK_RATIOS, SCENARIO_RATIOS, build_epoch, effective_to_text, rank_key
from src.tef_common import (
    COALITION_NAMES,
    COALITIONS,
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

BASELINE = "scca"
SEED = 42
EPOCHS = 12
POOL_EPOCHS = 4
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 0.01
EVAL_STEPS = 100
SAVE_STEPS = 10
PATIENCE = 5
MIN_DELTA = 1e-4
HEAD_DIM = 128
POOL_DIM = 128
POOL_AUX_WEIGHT = 0.25
REASONER_LAYERS = 2
REASONER_HEADS = 4
DROPOUT = 0.1
P_TOKEN_BUDGET = 512
MAX_LENGTH = 16384
ENCODE_BATCH_SIZE = 1
ATTENTION_QUERY_CHUNK = 128
ENCODE_TOKEN_BUDGET = 16384 * 2
TOKEN_CACHE_MB = 256
N_PAIRS = 10017
REPO = "NasrinImp/COCO_AI"
REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval SCCA baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="eval")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


class PoolTrainingModel(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.pooler = TokenPooler(embed_dim, POOL_DIM)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, HEAD_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HEAD_DIM, 1),
        )

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pooler(hidden, mask)).squeeze(-1)


class DECBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(HEAD_DIM)
        self.key_norm = nn.LayerNorm(HEAD_DIM)
        self.attention = nn.MultiheadAttention(HEAD_DIM, REASONER_HEADS, dropout=DROPOUT, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.ffn_norm = nn.LayerNorm(HEAD_DIM)
        self.ffn = nn.Sequential(nn.Linear(HEAD_DIM, 4 * HEAD_DIM), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(4 * HEAD_DIM, HEAD_DIM))

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        active = valid.any(dim=1).nonzero(as_tuple=True)[0]
        if active.numel():
            keys = self.key_norm(tokens[active])
            update, _ = self.attention(self.query_norm(query[active]), keys, keys, key_padding_mask=~valid[active], need_weights=False)
            query = query.index_copy(0, active, query[active] + self.dropout(update))
        return query + self.dropout(self.ffn(self.ffn_norm(query)))


class CoalitionHead(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.projection = nn.Linear(embed_dim, HEAD_DIM)
        self.type_embedding = nn.Parameter(torch.empty(len(COALITIONS), HEAD_DIM))
        self.dec = nn.Parameter(torch.empty(1, 1, HEAD_DIM))
        nn.init.normal_(self.type_embedding, std=0.02)
        nn.init.normal_(self.dec, std=0.02)
        self.blocks = nn.ModuleList([DECBlock() for _ in range(REASONER_LAYERS)])
        self.classifier = nn.Sequential(nn.LayerNorm(HEAD_DIM), nn.Linear(HEAD_DIM, HEAD_DIM), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(HEAD_DIM, 1))

    def forward(self, embeddings: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        tokens = self.projection(embeddings) + self.type_embedding.unsqueeze(0)
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
        query = self.dec.expand(embeddings.shape[0], -1, -1)
        for block in self.blocks:
            query = block(query, tokens, valid)
        return self.classifier(query[:, 0]).squeeze(-1)


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    expt_dir = resolve_experiments_dir(root)

    out = expt_dir / (f"{BASELINE}_eval" if args.mode == "eval" else BASELINE) / "fusion"
    pool_out = expt_dir / BASELINE / "pooling"
    weights = weight_dir / f"{BASELINE}.pt"
    frozen_features_dir = data_dir / "features" / BASELINE

    seed_all(SEED)
    dtype = configure_determinism("auto")
    device = get_device()
    resume = not args.no_resume

    checkpoint = None
    p_budget = P_TOKEN_BUDGET
    if args.mode == "eval" or (resume and weights.is_file()):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        p_budget = checkpoint["run_config"].get("provenance_token_budget", p_budget)
        if args.mode == "eval" and checkpoint["run_config"].get("stage") == "pooling":
            raise ValueError(f"SCCA evaluation requires a fusion checkpoint: {weights}")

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
        return read_coalition_split(data_dir, split, mode, tokenizer, p_budget)

    train_s = train_f = None
    if args.mode == "train":
        train_s = read_semantics(data_dir, "train")
        train_f = read_train_forensic_texts(data_dir, N_PAIRS)

    validation = read_split("validation", "controlled")

    def run_cfg(stage: str, epochs: int, **details) -> dict:
        return {
            "baseline": BASELINE,
            "stage": stage,
            "model": DEFAULT_MODEL_ID,
            "model_revision": DEFAULT_MODEL_REVISION,
            "instruction": DEFAULT_INSTRUCTION,
            "provenance_token_budget": p_budget,
            "max_length": MAX_LENGTH,
            "backbone_frozen": True,
            "head_dim": HEAD_DIM,
            "pool_dim": POOL_DIM,
            "reasoner_layers": REASONER_LAYERS,
            "reasoner_heads": REASONER_HEADS,
            "dropout": DROPOUT,
            "seed": SEED,
            "epochs": epochs,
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
            **details,
        }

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

    def largest_coalition(texts: list[str | None]) -> int:
        return max((j for j, text in enumerate(texts) if text is not None), key=lambda j: (len(COALITIONS[j]), j))

    def backward_pool_batch(model, batch, epoch, scaler):
        texts, targets, weights_list = [], [], []
        for row, coalitions in zip(batch, batch_texts(batch)):
            largest = largest_coalition(coalitions)
            texts.append(coalitions[largest])
            targets.append(row["label"])
            weights_list.append(1.0 / len(batch))
            smaller = [j for j, text in enumerate(coalitions) if text is not None and j != largest]
            if smaller and POOL_AUX_WEIGHT:
                index = rank_key(SEED, "pool_aux", epoch, row["pair_id"]) % len(smaller)
                texts.append(coalitions[smaller[index]])
                targets.append(row["label"])
                weights_list.append(POOL_AUX_WEIGHT / len(batch))
        total = 0.0
        for indices, hidden, mask in encoder.batches(texts):
            y = torch.tensor([targets[i] for i in indices], dtype=torch.float32, device=device)
            w = torch.tensor([weights_list[i] for i in indices], dtype=torch.float32, device=device)
            loss = (nn.functional.binary_cross_entropy_with_logits(model(hidden, mask), y, reduction="none") * w).sum()
            scaler.scale(loss).backward()
            total += loss.item()
        return total

    @torch.no_grad()
    def pool_validation_scores(model, rows):
        model.eval()
        texts = [row["texts"][largest_coalition(row["texts"])] for row in rows]
        scores = np.empty(len(rows))
        for indices, hidden, mask in encoder.batches(texts):
            scores[indices] = torch.sigmoid(model(hidden, mask)).cpu().numpy()
        return scores

    if args.mode == "train" and (checkpoint is None or checkpoint["run_config"]["stage"] == "pooling"):
        pool_run = run_cfg(
            "pooling",
            POOL_EPOCHS,
            pooling="shared_query_attention_l2",
            aux_weight=POOL_AUX_WEIGHT,
            selection_input="largest_available_coalition",
        )
        pool_model, pool_checkpoint = fit_tef(
            lambda: PoolTrainingModel(embed_dim),
            backward_pool_batch,
            lambda current: pool_validation_scores(current, validation),
            validation,
            pool_run,
            pool_out,
            weights,
            POOL_EPOCHS,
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
            n_pairs=N_PAIRS,
            generators=GENERATORS,
        )
        pool_scores = pool_validation_scores(pool_model, validation)
        write_json(pool_out / "validation_metrics.json", breakdown_report(validation, pool_scores))
        pool_extra = {
            "pooler": cpu_state(pool_model.pooler),
            "pool_classifier": cpu_state(pool_model.classifier),
            "pool_head_config": {"head_dim": HEAD_DIM, "dropout": DROPOUT},
            "pooling_run_config": pool_run,
            "pooling_step": pool_checkpoint["step"],
            "pooling_epoch": pool_checkpoint["epoch"],
            "pooling_validation_controlled_accuracy": pool_checkpoint["validation_controlled_accuracy"],
        }
        pooler = pool_model.pooler.eval().requires_grad_(False)
        del pool_model
    else:
        if args.mode == "train":
            pool_extra = {
                key: checkpoint[key]
                for key in (
                    "pooler",
                    "pool_classifier",
                    "pool_head_config",
                    "pooling_run_config",
                    "pooling_step",
                    "pooling_epoch",
                    "pooling_validation_controlled_accuracy",
                )
            }
        pooler = TokenPooler(embed_dim, POOL_DIM).to(device)
        pooler.load_state_dict(checkpoint["pooler"])
        pooler.eval().requires_grad_(False)

    cached_epoch = None
    cached_features = None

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
        if args.mode == "train" and path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        chunks = [frozen_features([row["texts"] for row in rows[start : start + BATCH_SIZE]]) for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"Encode {split}/{mode}")]
        features = {key: torch.cat([chunk[key] for chunk in chunks]) for key in ("vectors", "valid")}
        if args.mode == "train":
            atomic_torch_save(features, path)
        return features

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

    if args.mode == "train":
        validation_features = split_vectors("validation", "controlled", validation)
        run = run_cfg(
            "fusion",
            EPOCHS,
            pooling="shared_query_attention_l2",
            pooler_frozen=True,
            projection="linear",
            sdpa_backend="auto",
            pooling_order=list(COALITION_NAMES),
        )
        model, checkpoint = fit_tef(
            lambda: CoalitionHead(embed_dim),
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
        model = CoalitionHead(embed_dim).to(device)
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
