from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.common import (
    atomic_torch_save,
    display_table,
    file_hash,
    get_device,
    seed_all,
    state_hash,
    write_json,
)
from src.metrics import breakdown_report, metrics_for
from src.provenance import (
    GENERATORS,
    IMAGE_COLUMNS,
    MASK_RATIOS,
    SCENARIO_RATIOS,
    build_epoch,
    effective_to_text,
    natural_to_effective,
    pool_provenance,
    tokenize_provenance,
)

REPO = "NasrinImp/COCO_AI"
REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"
N_PAIRS = 10017
SEED = 42
EPOCHS = 12
EVAL_BATCH_SIZE = 64
EVAL_STEPS = 100
SAVE_STEPS = 100
PATIENCE = 5
LR = 1e-4
WEIGHT_DECAY = 0.01
F_DIM = 1097


class MLPFusion(nn.Module):
    """Late-fusion MLP over branch projections and availability masks."""

    def __init__(self, branches: tuple[str, ...], dims: dict[str, int], use_head_dropout: bool = True):
        super().__init__()
        self.branches = branches
        self.projections = nn.ModuleDict(
            {
                branch: nn.Sequential(nn.LayerNorm(dims[branch]), nn.Linear(dims[branch], 128), nn.GELU())
                for branch in branches
            }
        )
        in_dim = 128 * len(branches) + sum(1 for b in branches if b != "f")
        layers: list[nn.Module] = [nn.Linear(in_dim, 128), nn.GELU()]
        if use_head_dropout:
            layers.append(nn.Dropout(0.1))
        layers.append(nn.Linear(128, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, features: dict[str, torch.Tensor], available: dict[str, torch.Tensor]) -> torch.Tensor:
        projected = [self.projections[b](features[b]) * available[b][:, None] for b in self.branches]
        masks = [available[b][:, None] for b in self.branches if b != "f"]
        return self.head(torch.cat(projected + masks, dim=1)).squeeze(1)


def run_mlp_baseline(
    baseline: str,
    root: Path,
    data_dir: Path,
    weight_dir: Path,
    expt_dir: Path,
    *,
    mode: str = "train",
    resume: bool = False,
    splits: tuple[str, ...] = ("validation", "test"),
) -> None:
    """Train and/or evaluate SF, SP, or SFP MLP fusion baseline."""
    branches_map = {"sf": ("s", "f"), "sp": ("s", "p"), "sfp": ("s", "f", "p")}
    branches = branches_map[baseline]
    batch_size = 16 if baseline == "sfp" else 32
    use_head_dropout = baseline != "sfp"
    provenance_modes = ("controlled",) if baseline == "sf" else ("controlled", "raw")

    out = expt_dir / baseline
    weights = weight_dir / f"{baseline}.pt"
    out.mkdir(parents=True, exist_ok=True)
    weights.parent.mkdir(parents=True, exist_ok=True)

    seed_all(SEED)
    device = get_device()

    s_checkpoint = torch.load(weight_dir / "s.pt", map_location="cpu", weights_only=True)
    s_run = s_checkpoint["run_config"]
    s_pool = {k: v for k, v in s_checkpoint["model"].items() if k.startswith("pooler.")}
    s_signature = {
        "model": s_run["model"],
        "revision": s_run["model_revision"],
        "max_length": s_run["max_length"],
        "pooling": "native_pooler",
        "precision": "fp32",
    }
    s_hash = state_hash(s_pool, s_signature)
    s_dim = s_pool["pooler.dense.weight"].shape[0]
    s_zero = np.zeros(s_dim, dtype=np.float32)

    s_features_root = data_dir / "features" / "s" / "pooled"
    s_chunk_size = 1024
    s_model = s_tokenizer = None
    semantic_inputs: dict[str, str] = {}

    @torch.inference_mode()
    def encode_s(texts: list[str]) -> np.ndarray:
        nonlocal s_model, s_tokenizer
        if s_model is None:
            s_tokenizer = AutoTokenizer.from_pretrained(s_run["model"], revision=s_run["model_revision"])
            s_model = (
                AutoModelForSequenceClassification.from_pretrained(
                    s_run["model"], revision=s_run["model_revision"], num_labels=2
                )
                .float()
                .to(device)
            )
            s_model.load_state_dict(s_checkpoint["model"], strict=False)
            s_model.eval().requires_grad_(False)
        vectors = []
        for start in range(0, len(texts), EVAL_BATCH_SIZE):
            tokens = s_tokenizer(
                texts[start : start + EVAL_BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=s_run["max_length"],
                return_tensors="pt",
            )
            hidden = s_model.deberta(**{k: v.to(device) for k, v in tokens.items()}).last_hidden_state
            vectors.append(s_model.pooler(hidden).cpu().numpy())
        return np.concatenate(vectors)

    def semantic_cache(split: str) -> dict:
        path = data_dir / f"features/s/{split}/reports.jsonl"
        digest = file_hash(path)
        semantic_inputs[split] = digest
        records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        records = [r for r in records if r.get("report", "").strip()]
        key_fn = (lambda r: (int(r["pair_id"]), r["image_column"])) if split == "train" else (lambda r: r["image_name"])
        records.sort(key=key_fn)
        folder = (s_features_root / s_hash / split / digest) if baseline == "sf" else (s_features_root / split)
        folder.mkdir(parents=True, exist_ok=True)
        vectors = np.empty((len(records), s_dim), dtype=np.float32)
        for start in tqdm(range(0, len(records), s_chunk_size), desc=f"Cache S {split}", unit="chunk"):
            chunk = records[start : start + s_chunk_size]
            target = folder / f"{start:06d}.npy"
            try:
                values = np.load(target, allow_pickle=False)
            except (FileNotFoundError, ValueError, EOFError):
                values = encode_s([r["report"] for r in chunk])
                tmp = target.with_name(target.name + ".tmp")
                np.save(tmp, values)
                tmp.with_suffix(".tmp.npy").replace(target) if not tmp.exists() else tmp.replace(target)
            vectors[start : start + len(chunk)] = values
        return {key_fn(record): vector for record, vector in zip(records, vectors)}

    needed_splits = dict.fromkeys((("train",) if mode == "train" else ()) + ("validation",) + splits)
    semantic = {split: semantic_cache(split) for split in needed_splits}
    s_model = s_tokenizer = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dims: dict[str, int] = {"s": s_dim}
    f_features = data_dir / "features" / "f"
    source_runs = {"s": s_run}
    source_hashes = {"s": s_hash}

    if "f" in branches:
        dims["f"] = F_DIM
        f_manifest_path = f_features / "train/manifest.json"
        f_manifest = json.loads(f_manifest_path.read_text(encoding="utf-8"))
        source_hashes["f"] = file_hash(f_manifest_path)
        source_runs["f"] = f_manifest

    p_tokenizer = p_encoder = None
    p_token_budget = 512
    if "p" in branches:
        p_checkpoint = torch.load(weight_dir / "p.pt", map_location="cpu", weights_only=True)
        p_run = p_checkpoint["run_config"]
        p_token_budget = p_run.get("provenance_token_budget", 512)
        p_state = {k.removeprefix("encoder."): v for k, v in p_checkpoint["model"].items() if k.startswith("encoder.")}
        p_tokenizer = AutoTokenizer.from_pretrained(p_run["model"], revision=p_run.get("model_revision"))
        p_encoder = AutoModel.from_config(AutoConfig.from_pretrained(p_run["model"], revision=p_run.get("model_revision"))).float()
        p_encoder.load_state_dict(p_state)
        p_encoder.to(device).eval().requires_grad_(False)
        dims["p"] = p_encoder.config.hidden_size
        del p_checkpoint, p_state

    @torch.no_grad()
    def encode_p(rows: list[dict]) -> torch.Tensor:
        vectors = torch.zeros(len(rows), dims["p"], device=device)
        indices = [i for i, row in enumerate(rows) if row["available"]]
        for start in range(0, len(indices), EVAL_BATCH_SIZE):
            ids = indices[start : start + EVAL_BATCH_SIZE]
            tokens = tokenize_provenance(p_tokenizer, [rows[i]["text"] for i in ids], device)
            vectors[ids] = pool_provenance(p_encoder, tokens)
        return vectors

    def load_train_f() -> np.ndarray:
        vectors = np.empty((N_PAIRS, len(IMAGE_COLUMNS), F_DIM), dtype=np.float32)
        for start in tqdm(range(0, N_PAIRS, f_manifest["chunk_pairs"]), desc="Load F train", unit="chunk"):
            with np.load(f_features / "train/chunks" / f"{start:05d}.npz", allow_pickle=False) as saved:
                vectors[saved["pair_ids"]] = saved["features"]
        return vectors

    def batch_inputs(rows: list[dict]):
        features = {"s": torch.from_numpy(np.stack([r["s"] for r in rows])).to(device)}
        available = {"s": torch.tensor([r["s_available"] for r in rows], dtype=torch.float32, device=device)}
        if "f" in branches:
            features["f"] = torch.from_numpy(np.stack([r["f"] for r in rows])).to(device)
            available["f"] = torch.ones(len(rows), device=device)
        if "p" in branches:
            features["p"] = torch.from_numpy(np.stack([r["p"] for r in rows])).to(device) if "p" in rows[0] else encode_p(rows)
            available["p"] = torch.tensor([r["available"] for r in rows], dtype=torch.float32, device=device)
        return features, available

    split_rows: dict[tuple[str, str], list[dict]] = {}

    def read_split(split: str, prov_mode: str = "controlled") -> list[dict]:
        cache_key = (split, prov_mode)
        if cache_key in split_rows:
            return split_rows[cache_key]
        metadata = pd.read_csv(data_dir / f"raw/metadata/{split}.csv", keep_default_na=False)
        f_lookup = None
        if "f" in branches:
            with np.load(f_features / split / "features.npz", allow_pickle=False) as saved:
                vectors = np.concatenate((saved["embeddings"], saved["logits"][:, None]), axis=1).astype(np.float32)
                f_lookup = dict(zip(saved["image_names"].tolist(), vectors))
        provenance = None
        if "p" in branches:
            path = data_dir / f"features/p/{split}.jsonl"
            provenance = {r["image_name"]: r for r in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())}

        rows = []
        for meta in metadata.to_dict("records"):
            name = meta["image_name"]
            row = {k: meta[k] for k in ("image_name", "source", "generator")}
            row.update(label=int(meta["label"]), s=semantic[split].get(name, s_zero), s_available=name in semantic[split])
            if f_lookup is not None:
                row["f"] = f_lookup[name]
            if provenance is not None:
                record = provenance[name]
                effective = record["effective"] if prov_mode == "controlled" else natural_to_effective(record["natural"])
                text = effective_to_text(effective, p_tokenizer, p_token_budget)
                row.update(scenario=record["assignment"]["scenario"], available=text is not None, text=text or "")
            rows.append(row)

        if "p" in branches:
            p_vectors = encode_p(rows).cpu().numpy()
            for row, vector in zip(rows, p_vectors):
                row["p"] = vector
        split_rows[cache_key] = rows
        return rows

    @torch.inference_mode()
    def evaluate(model: MLPFusion, rows: list[dict]):
        model.eval()
        scores = []
        for start in range(0, len(rows), EVAL_BATCH_SIZE):
            inputs, available = batch_inputs(rows[start : start + EVAL_BATCH_SIZE])
            values = model(inputs, available).sigmoid()
            if baseline == "sp":
                values[available["s"] + available["p"] == 0] = 0.5
            scores.extend(values.cpu().tolist())
        return np.asarray(scores), {"overall": metrics_for(rows, scores)}

    train_f = load_train_f() if (mode == "train" and "f" in branches) else None

    def train_rows(epoch: int) -> list[dict]:
        rows = build_epoch(epoch, n_pairs=N_PAIRS, generators=GENERATORS, seed=SEED)
        result = []
        for row in rows:
            column = row["generator"] if row["label"] else "coco_image"
            key = (row["pair_id"], column)
            row.update(s=semantic["train"].get(key, s_zero), s_available=key in semantic["train"])
            if train_f is not None:
                row["f"] = train_f[row["pair_id"], IMAGE_COLUMNS.index(column)]
            if "p" in branches:
                text = effective_to_text(row["effective"], p_tokenizer, p_token_budget)
                row.update(available=text is not None, text=text or "")
                if baseline == "sp" and (not row["s_available"] and not row["available"]):
                    continue
            result.append(row)
        return result

    if mode == "train":
        validation = read_split("validation", "controlled")
        run: dict[str, object] = {
            "baseline": baseline,
            "branches": list(branches),
            "train_repo": REPO,
            "train_revision": REVISION,
            "pairs": N_PAIRS,
            "generators": list(GENERATORS),
            "sampling": "balanced_pairs_rotating_generator",
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": batch_size,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "projection_dim": 128,
            "head_hidden": 128,
            "dropout": 0.1,
            "selection_metric": "validation_accuracy_at_0.5",
            "threshold": 0.5,
            "eval_steps": EVAL_STEPS,
            "save_steps": SAVE_STEPS,
            "early_stopping_patience": PATIENCE,
            "early_stopping_min_delta": 1e-4,
        }
        if baseline == "sf":
            inputs = {
                "s_train": semantic_inputs["train"],
                "s_validation": semantic_inputs["validation"],
                "validation_metadata": file_hash(data_dir / "raw/metadata/validation.csv"),
                "f_validation": file_hash(f_features / "validation/features.npz"),
            }
            run.update(source_runs=source_runs, source_hashes=source_hashes, inputs=inputs, checkpoint_protocol="step_v1")
        else:
            run.update(scenario_ratios=list(SCENARIO_RATIOS), mask_ratios=list(MASK_RATIOS))

        torch.manual_seed(SEED)
        fusion = MLPFusion(branches, dims, use_head_dropout=use_head_dropout).to(device)
        optimizer = torch.optim.AdamW(fusion.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        start_epoch = start_batch = step = bad_checks = 0
        stopping_accuracy = -1.0
        total_loss, seen, history, best = 0.0, 0, [], None
        saved_rng = None
        if resume and weights.exists():
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
            state = ckpt["training"]
            fusion.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch, start_batch, step = state["next_epoch"], state["next_batch"], state["step"]
            total_loss, seen, history = state["total_loss"], state["seen"], state["history"]
            saved_rng = state["rng"]
            stopping_accuracy, bad_checks = -1.0, 0
            for check in history:
                if check["validation_accuracy"] > stopping_accuracy + 1e-4:
                    stopping_accuracy, bad_checks = check["validation_accuracy"], 0
                else:
                    bad_checks += 1
            if ckpt["model"] is not None:
                best = {key: ckpt[key] for key in ("model", "step", "epoch", "validation_accuracy")}
        write_json(out / "run_config.json", run)

        def snapshot():
            return {k: v.detach().cpu().clone() for k, v in fusion.state_dict().items()}

        def assess(epoch: int) -> bool:
            nonlocal best, total_loss, seen, stopping_accuracy, bad_checks
            _, result = evaluate(fusion, validation)
            metrics = result["overall"]
            accuracy = float(metrics["accuracy"])
            history.append({"step": step, "epoch": epoch, "loss": total_loss / seen, "validation_accuracy": accuracy, "validation_roc_auc": float(metrics["roc_auc"])})
            write_json(out / "training_history.json", history)
            improved = best is None or accuracy > best["validation_accuracy"]
            if improved:
                best = {"model": snapshot(), "step": step, "epoch": epoch, "validation_accuracy": accuracy}
                write_json(out / "validation_metrics.json", result)
            if accuracy > stopping_accuracy + 1e-4:
                stopping_accuracy, bad_checks = accuracy, 0
            else:
                bad_checks += 1
            print(f"Step {step}: loss={total_loss / seen:.4f}, val_acc={accuracy:.4f}")
            total_loss, seen = 0.0, 0
            return improved

        def persist(next_epoch: int, next_batch: int, finished: bool):
            selected = best or {"model": None, "step": 0, "epoch": 0, "validation_accuracy": None}
            payload = {
                **selected,
                "run_config": run,
                "checkpoint_format": "step_v1",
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
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
                    "finished": finished,
                },
            }
            atomic_torch_save(payload, weights)

        if bad_checks < PATIENCE:
            stop = False
            for epoch in range(start_epoch, EPOCHS):
                torch.manual_seed(SEED + epoch)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(SEED + epoch)
                rows = train_rows(epoch)
                order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
                batches = (len(rows) + batch_size - 1) // batch_size
                first = start_batch if epoch == start_epoch else 0
                if saved_rng is not None and first:
                    torch.set_rng_state(saved_rng["torch"])
                    if torch.cuda.is_available():
                        torch.cuda.set_rng_state_all(saved_rng["cuda"])
                for index in tqdm(range(first, batches), initial=first, total=batches, desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch"):
                    batch = [rows[i] for i in order[index * batch_size : (index + 1) * batch_size]]
                    fusion.train()
                    optimizer.zero_grad(set_to_none=True)
                    features, available = batch_inputs(batch)
                    labels = torch.tensor([r["label"] for r in batch], dtype=torch.float32, device=device)
                    loss = nn.functional.binary_cross_entropy_with_logits(fusion(features, available), labels)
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

        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        train_f = None
    else:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)

    fusion = MLPFusion(branches, dims, use_head_dropout=use_head_dropout).to(device)
    fusion.load_state_dict(checkpoint["model"])
    fusion.eval()

    for split in splits:
        for prov_mode in provenance_modes:
            rows = read_split(split, prov_mode)
            scores, _ = evaluate(fusion, rows)
            if "p" in branches:
                result = breakdown_report(rows, scores, prov_mode)
            else:
                result = breakdown_report(rows, scores, prov_mode)
                result.pop("by_scenario", None)
                result.pop("by_availability", None)
            result.update(checkpoint_step=checkpoint["step"], checkpoint_epoch=checkpoint["epoch"], threshold=0.5, mode=prov_mode)
            if baseline == "sf":
                result["source_hashes"] = source_hashes
            prefix = split if prov_mode == "controlled" else f"{split}_raw"
            write_json(out / f"{prefix}_metrics.json", result)
            frame = pd.DataFrame(
                [
                    {k: v for k, v in row.items() if k in ("image_name", "label", "source", "generator", "scenario", "s_available", "available")}
                    | {"score": float(score), "prediction": int(score >= 0.5)}
                    for row, score in zip(rows, scores)
                ]
            )
            frame.to_csv(out / f"{prefix}_predictions.csv", index=False)
            frame[frame.label.eq(1)].groupby("generator").agg(n=("image_name", "size"), ai_recall=("prediction", "mean")).to_csv(out / f"{prefix}_per_generator.csv")
            frame[frame.label.eq(0)].groupby("source").agg(n=("image_name", "size"), false_positive_rate=("prediction", "mean")).to_csv(out / f"{prefix}_per_real_source.csv")
            print(f"{split} — {prov_mode}, best step {checkpoint['step']}")
            display_table(pd.Series(result["overall"], name="value").to_frame())
