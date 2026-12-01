"""Provenance branch (P): DeBERTa-v3-xsmall encoder over normalized provenance JSON."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
from src.provenance import (
    GENERATORS,
    MASK_RATIOS,
    SCENARIO_RATIOS,
    SCENARIOS,
    build_epoch,
    effective_to_text,
    natural_to_effective,
    pool_provenance,
    tokenize_provenance,
)

MODEL_ID = "microsoft/deberta-v3-xsmall"
TRAIN_REPO = "NasrinImp/COCO_AI"
TRAIN_REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"
N_PAIRS = 10017
SEED = 42
EPOCHS = 6
EVAL_STEPS = 100
SAVE_STEPS = 100
PATIENCE = 5
BATCH_SIZE = 16
MAX_LENGTH = 512
P_TOKEN_BUDGET = MAX_LENGTH
ENCODER_LR = 2e-5
HEAD_LR = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval P provenance text classifier.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-final-test", action="store_true")
    return parser.parse_args()


class ProvenanceClassifier(nn.Module):
    def __init__(self, model_id: str = MODEL_ID, model_revision: str | None = None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id, revision=model_revision).float()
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


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    out = resolve_experiments_dir(root) / "p"
    weight_path = weight_dir / "p.pt"

    seed_all(SEED)
    device = get_device()
    out.mkdir(parents=True, exist_ok=True)
    weight_path.parent.mkdir(parents=True, exist_ok=True)

    model_revision = None
    if args.mode == "eval":
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=True)
        model_id = ckpt["run_config"]["model"]
        model_revision = ckpt["run_config"].get("model_revision")
        token_budget = ckpt["run_config"].get("provenance_token_budget", P_TOKEN_BUDGET)
    else:
        model_id = MODEL_ID
        token_budget = P_TOKEN_BUDGET

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)

    def read_split(split: str, mode: str = "controlled") -> list[dict]:
        metadata_path = data_dir / "raw" / "metadata" / f"{split}.csv"
        provenance_path = data_dir / "features" / "p" / f"{split}.jsonl"
        with metadata_path.open(newline="", encoding="utf-8") as handle:
            metadata = {r["image_name"]: r for r in csv.DictReader(handle)}
        with provenance_path.open(encoding="utf-8") as handle:
            provenance = [json.loads(line) for line in handle if line.strip()]
        rows = []
        for record in provenance:
            meta = metadata[record["image_name"]]
            effective = record["effective"] if mode == "controlled" else natural_to_effective(record["natural"])
            text = effective_to_text(effective, tokenizer, token_budget)
            rows.append(
                {
                    "image_name": record["image_name"],
                    "label": int(meta["label"]),
                    "source": meta["source"],
                    "generator": meta["generator"],
                    "scenario": record["assignment"]["scenario"],
                    "available": text is not None,
                    "text": text or "",
                }
            )
        return rows

    def tokenize(batch: list[dict]):
        return tokenize_provenance(tokenizer, [r["text"] for r in batch], device)

    def metric_block(rows: list[dict], probabilities) -> dict:
        y = np.asarray([r["label"] for r in rows], dtype=int)
        p = np.asarray(probabilities, dtype=float)
        pred = (p > 0.5).astype(int)
        result = {
            "n": len(y),
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
            "ai_precision": precision_score(y, pred, zero_division=0),
            "ai_recall": recall_score(y, pred, zero_division=0),
            "ai_f1": f1_score(y, pred, zero_division=0),
            "confusion_matrix_real_ai": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        }
        if len(set(y)) == 2:
            result.update(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p))
        return result

    @torch.no_grad()
    def evaluate(model: ProvenanceClassifier, rows: list[dict]):
        model.eval()
        probs = np.full(len(rows), 0.5, dtype=float)
        available = [(i, r) for i, r in enumerate(rows) if r["available"]]
        for start in range(0, len(available), BATCH_SIZE * 2):
            batch = available[start : start + BATCH_SIZE * 2]
            tokens = tokenize([r for _, r in batch])
            values = torch.sigmoid(model(tokens)).cpu().numpy()
            for (i, _), value in zip(batch, values):
                probs[i] = float(value)
        overall = metric_block(rows, probs)
        by_scenario = {}
        for scenario in SCENARIOS:
            ids = [i for i, r in enumerate(rows) if r["scenario"] == scenario]
            by_scenario[scenario] = metric_block([rows[i] for i in ids], probs[ids])
        by_generator = {}
        for generator in sorted({r["generator"] for r in rows if r["label"] == 1}):
            ids = [i for i, r in enumerate(rows) if r["label"] == 1 and r["generator"] == generator]
            by_generator[generator] = {"n": len(ids), "ai_recall": float((probs[ids] > 0.5).mean())}
        return probs, {"overall": overall, "by_scenario": by_scenario, "by_generator": by_generator}

    validation = read_split("validation")
    config = {
        "train_repo": TRAIN_REPO,
        "train_revision": TRAIN_REVISION,
        "pairs": N_PAIRS,
        "generators": GENERATORS,
        "seed": SEED,
        "epochs": EPOCHS,
        "model": model_id,
        "model_revision": model_revision,
        "max_length": MAX_LENGTH,
        "provenance_token_budget": token_budget,
        "batch_size": BATCH_SIZE,
        "encoder_lr": ENCODER_LR,
        "head_lr": HEAD_LR,
        "selection_metric": "validation_accuracy_at_0.5",
        "threshold": 0.5,
        "scenario_ratios": SCENARIO_RATIOS,
        "mask_ratios": MASK_RATIOS,
        "p0_probability": 0.5,
        "eval_steps": EVAL_STEPS,
        "save_steps": SAVE_STEPS,
        "early_stopping_patience": PATIENCE,
        "early_stopping_min_delta": 0.0001,
    }

    def fit_steps(model, optimizer, run, make_rows, loss_for, validate, weights_path, grad_clip=None, patience=None):
        def snapshot():
            return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        scaler = torch.amp.GradScaler("cuda", enabled=False)
        start_epoch = start_batch = step = bad_checks = 0
        total_loss, seen, history, best = 0.0, 0, [], None
        best_accuracy = stopping_accuracy = -1.0
        saved_rng = None
        last = torch.load(weights_path, map_location="cpu", weights_only=True) if args.resume and weights_path.exists() else None
        if last is not None:
            state = last["training"]
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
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
                model.load_state_dict(best["model"])
                return best
        write_json(out / "run_config.json", run)

        def assess(epoch: int) -> bool:
            nonlocal best, best_accuracy, stopping_accuracy, bad_checks, total_loss, seen
            _, report = validate(model)
            metrics = report.get("overall", report)
            accuracy = float(metrics["accuracy"])
            history.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": total_loss / seen,
                    "validation_accuracy": accuracy,
                    "validation_roc_auc": float(metrics["roc_auc"]),
                }
            )
            write_json(out / "training_history.json", history)
            improved = accuracy > best_accuracy
            if improved:
                best_accuracy = accuracy
                best = {"model": snapshot(), "step": step, "epoch": epoch, "validation_accuracy": accuracy}
                write_json(out / "validation_metrics.json", report)
            if patience is not None:
                if accuracy > stopping_accuracy + 0.0001:
                    stopping_accuracy, bad_checks = accuracy, 0
                else:
                    bad_checks += 1
            print(f"Step {step}: loss={total_loss / seen:.4f}, val_acc={accuracy:.4f}")
            total_loss, seen = 0.0, 0
            return improved

        def persist(next_epoch: int, next_batch: int, finished: bool) -> None:
            selected = best or {"model": None, "step": 0, "epoch": 0, "validation_accuracy": None}
            rng = {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            payload = {
                **selected,
                "run_config": run,
                "training": {
                    "model": snapshot(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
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
                    "rng": rng,
                    "finished": finished,
                },
            }
            atomic_torch_save(payload, weights_path)

        if patience is not None and bad_checks >= patience:
            persist(start_epoch, start_batch, True)
            model.load_state_dict(best["model"])
            return best

        stop = False
        for epoch in range(start_epoch, EPOCHS):
            torch.manual_seed(SEED + epoch)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED + epoch)
            rows = make_rows(epoch)
            order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
            batches = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
            first = start_batch if epoch == start_epoch else 0
            if saved_rng is not None and first:
                torch.set_rng_state(saved_rng["torch"])
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(saved_rng["cuda"])
            for index in tqdm(range(first, batches), initial=first, total=batches, desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch"):
                batch = [rows[i] for i in order[index * BATCH_SIZE : (index + 1) * BATCH_SIZE]]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(batch)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                step += 1
                total_loss += float(loss.item()) * len(batch)
                seen += len(batch)
                next_epoch, next_batch = epoch, index + 1
                if next_batch == batches:
                    next_epoch, next_batch = epoch + 1, 0
                final = next_epoch == EPOCHS and next_batch == 0
                evaluated = step % EVAL_STEPS == 0 or final
                improved = assess(epoch + 1) if evaluated else False
                stop = patience is not None and bad_checks >= patience
                finished = stop or final
                if step % SAVE_STEPS == 0 or improved or finished:
                    persist(next_epoch, next_batch, finished)
                if stop:
                    break
            if stop:
                break
        model.load_state_dict(best["model"])
        return best

    model = ProvenanceClassifier(model_id=model_id, model_revision=model_revision).to(device)
    if args.mode == "train":
        optimizer = torch.optim.AdamW(
            [{"params": model.encoder.parameters(), "lr": ENCODER_LR}, {"params": model.head.parameters(), "lr": HEAD_LR}],
            weight_decay=0.01,
        )
        criterion = nn.BCEWithLogitsLoss()

        def make_rows(epoch: int) -> list[dict]:
            rows = []
            for row in build_epoch(epoch, n_pairs=N_PAIRS, generators=GENERATORS, seed=SEED):
                text = effective_to_text(row["effective"], tokenizer, token_budget)
                if text is not None:
                    rows.append({"text": text, "label": row["label"]})
            return rows

        def loss_for(batch: list[dict]):
            labels = torch.tensor([row["label"] for row in batch], dtype=torch.float32, device=device)
            return criterion(model(tokenize(batch)), labels)

        fit_steps(
            model,
            optimizer,
            config,
            make_rows,
            loss_for,
            lambda current: evaluate(current, validation),
            weight_path,
            grad_clip=1.0,
            patience=PATIENCE,
        )

    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    _, validation_metrics = evaluate(model, validation)
    overall = validation_metrics["overall"]
    print(f"Validation — best step {checkpoint.get('step')}, epoch {checkpoint['epoch']} | n={overall['n']}")
    print(
        f"Accuracy: {overall['accuracy']:.4f} | Precision AI: {overall['ai_precision']:.4f} | "
        f"Recall AI: {overall['ai_recall']:.4f} | F1 AI: {overall['ai_f1']:.4f}"
    )

    if not args.skip_final_test:
        for split in ("validation", "test"):
            for mode in ("controlled", "raw"):
                rows = read_split(split, mode)
                probabilities, report = evaluate(model, rows)
                if mode == "raw":
                    report.pop("by_scenario", None)
                prefix = split if mode == "controlled" else f"{split}_raw"
                write_json(out / f"{prefix}_metrics.json", report)
                with (out / f"{prefix}_predictions.csv").open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(["image_name", "label", "source", "generator", "p_ai"])
                    writer.writerows(
                        ([r["image_name"], r["label"], r["source"], r["generator"], float(p)] for r, p in zip(rows, probabilities))
                    )
                print(split, mode, report["overall"])


if __name__ == "__main__":
    main()
