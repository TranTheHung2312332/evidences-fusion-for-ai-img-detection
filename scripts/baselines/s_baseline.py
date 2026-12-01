"""Semantic branch (S): DeBERTa-v3-xsmall classifier over VLM semantic reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.common import (
    atomic_torch_save,
    display_table,
    get_device,
    resolve_data_dir,
    resolve_experiments_dir,
    resolve_root,
    resolve_weight_dir,
    write_json,
)
from src.provenance import GENERATORS

MODEL_ID = "microsoft/deberta-v3-xsmall"
SEED = 42
EPOCHS = 6
EVAL_STEPS = 100
SAVE_STEPS = 100
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
MAX_LENGTH = 512
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
PATIENCE = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval S semantic report classifier.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    out = resolve_experiments_dir(root) / "s"
    weights = weight_dir / "s.pt"

    mode = args.mode
    resume = args.resume
    splits = tuple(args.splits)

    set_seed(SEED)
    device = get_device()
    out.mkdir(parents=True, exist_ok=True)
    weights.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = (
        torch.load(weights, map_location="cpu", weights_only=True)
        if weights.exists() and (mode == "eval" or resume)
        else None
    )
    if checkpoint is not None:
        model_id = checkpoint["run_config"]["model"]
        max_length = checkpoint["run_config"]["max_length"]
        model_revision = checkpoint["run_config"]["model_revision"]
    else:
        model_id = MODEL_ID
        max_length = MAX_LENGTH
        model_revision = HfApi().model_info(model_id).sha

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    collator = DataCollatorWithPadding(tokenizer)
    model = (
        AutoModelForSequenceClassification.from_pretrained(model_id, revision=model_revision, num_labels=2)
        .float()
        .to(device)
    )
    model.deberta.requires_grad_(False).eval()

    class ReportDataset(Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.tokens = tokenizer(frame["report"].tolist(), truncation=True, max_length=max_length)
            self.labels = frame["label"].astype(int).tolist()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index: int):
            return {key: values[index] for key, values in self.tokens.items()} | {"labels": self.labels[index]}

    def read_train() -> pd.DataFrame:
        frame = pd.read_json(data_dir / "features/s/train/reports.jsonl", lines=True)
        frame["pair_id"] = frame["pair_id"].astype(int)
        frame["label"] = frame["image_column"].ne("coco_image").astype(int)
        return frame.reset_index(drop=True)

    def read_split(split: str) -> pd.DataFrame:
        frame = pd.read_csv(data_dir / f"raw/metadata/{split}.csv", keep_default_na=False)
        reports = pd.read_json(data_dir / f"features/s/{split}/reports.jsonl", lines=True)
        reports = reports.set_index("image_name")["report"]
        frame["report"] = reports.loc[frame["image_name"]].to_numpy()
        frame["label"] = frame["label"].astype(int)
        return frame.sort_values("image_name").reset_index(drop=True)

    def epoch_indices(frame: pd.DataFrame, epoch: int) -> list[int]:
        lookup = {
            (int(row.pair_id), row.image_column): index
            for index, row in enumerate(frame.itertuples(index=False))
        }
        indices = []
        for pair in sorted(frame["pair_id"].unique()):
            generator = GENERATORS[(int(pair) + epoch) % len(GENERATORS)]
            real, ai = lookup.get((int(pair), "coco_image")), lookup.get((int(pair), generator))
            if real is not None and ai is not None:
                indices.extend((real, ai))
        return indices

    def metric_block(frame: pd.DataFrame, scores) -> dict:
        labels = frame["label"].to_numpy()
        predictions = (np.asarray(scores) >= 0.5).astype(int)
        result = {
            "n": len(frame),
            "accuracy": float(accuracy_score(labels, predictions)),
            "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
            "ai_precision": float(precision_score(labels, predictions, zero_division=0)),
            "ai_recall": float(recall_score(labels, predictions, zero_division=0)),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        }
        if len(np.unique(labels)) == 2:
            result.update(
                roc_auc=float(roc_auc_score(labels, scores)),
                average_precision=float(average_precision_score(labels, scores)),
            )
        return result

    @torch.inference_mode()
    def predict(dataset: Dataset) -> np.ndarray:
        model.eval()
        scores = []
        loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, collate_fn=collator)
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            scores.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
        return np.asarray(scores)

    def head_state() -> dict:
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
            if not key.startswith("deberta.")
        }

    validation = read_split("validation")
    validation_data = ReportDataset(validation)

    def fit_steps(model, optimizer, run, make_rows, loss_for, validate, weights_path, state_dict=None, load_state=None, scheduler=None, scaler=None, grad_clip=None, patience=None, extra=None):
        def snapshot():
            return state_dict() if state_dict else {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        def restore(state):
            if load_state:
                load_state(state)
            else:
                model.load_state_dict(state)

        scaler = scaler or torch.amp.GradScaler("cuda", enabled=False)
        start_epoch = start_batch = step = bad_checks = 0
        total_loss, seen, history, best = 0.0, 0, [], None
        best_accuracy = stopping_accuracy = -1.0
        saved_rng = None
        last = torch.load(weights_path, map_location="cpu", weights_only=True) if resume and weights_path.exists() else None
        if last is not None:
            if last["run_config"] != run or last.get("checkpoint_format") != "step_v1":
                raise ValueError("Checkpoint/config differs from current protocol; disable --resume to retrain.")
            state = last["training"]
            restore(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler"])
            start_epoch, start_batch, step = state["next_epoch"], state["next_batch"], state["step"]
            history, bad_checks = state["history"], state["bad_checks"]
            best_accuracy, stopping_accuracy = state["best_accuracy"], state["stopping_accuracy"]
            total_loss, seen, saved_rng = state["total_loss"], state["seen"], state["rng"]
            if last["model"] is not None:
                best = {key: last[key] for key in ("model", "step", "epoch", "validation_accuracy")}
            if state["finished"]:
                restore(best["model"])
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
                if accuracy > stopping_accuracy + 1e-4:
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
                **(extra or {}),
                **selected,
                "run_config": run,
                "checkpoint_format": "step_v1",
                "training": {
                    "model": snapshot(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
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
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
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
        restore(best["model"])
        return best

    def fit() -> dict:
        frame = read_train()
        data = ReportDataset(frame)
        schedules = [epoch_indices(frame, epoch) for epoch in range(EPOCHS)]
        manifest = json.loads((data_dir / "features/s/train/manifest.json").read_text(encoding="utf-8"))
        validation_manifest = json.loads((data_dir / "features/s/validation/manifest.json").read_text(encoding="utf-8"))
        run = {
            "baseline": "s",
            "model": model_id,
            "model_revision": model_revision,
            "max_length": max_length,
            "backbone_frozen": True,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "early_stopping_patience": PATIENCE,
            "eval_steps": EVAL_STEPS,
            "save_steps": SAVE_STEPS,
            "checkpoint_protocol": "step_v1",
            "generators": list(GENERATORS),
            "sampling": "balanced_pairs_rotating_generator",
            "train_repo": manifest["dataset"],
            "train_revision": manifest["dataset_revision"],
            "train_reports_sha256": manifest["reports_sha256"],
            "validation_reports_sha256": validation_manifest["reports_sha256"],
            "validation_metadata_sha256": hashlib.sha256(
                (data_dir / "raw/metadata/validation.csv").read_bytes()
            ).hexdigest(),
            "selection_metric": "validation_accuracy_at_0.5",
            "threshold": 0.5,
        }
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=WEIGHT_DECAY)
        steps = sum(math.ceil(len(indices) / BATCH_SIZE) for indices in schedules)
        scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * WARMUP_RATIO), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        def loss_for(indices):
            model.deberta.eval()
            batch = {key: value.to(device) for key, value in collator([data[i] for i in indices]).items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                return model(**batch).loss

        def validate(_current):
            scores = predict(validation_data)
            return scores, {"overall": metric_block(validation, scores)}

        return fit_steps(
            model,
            optimizer,
            run,
            lambda epoch: schedules[epoch],
            loss_for,
            validate,
            weights,
            state_dict=head_state,
            load_state=lambda state: model.load_state_dict(state, strict=False),
            scheduler=scheduler,
            scaler=scaler,
            grad_clip=1.0,
            patience=PATIENCE,
        )

    if mode == "train":
        best = fit()
    else:
        if checkpoint is None:
            raise FileNotFoundError(f"Checkpoint not found: {weights}")
        best = checkpoint

    model.load_state_dict(best["model"], strict=False)
    model.eval()

    for split in splits:
        frame = validation if split == "validation" else read_split(split)
        dataset = validation_data if split == "validation" else ReportDataset(frame)
        scores = predict(dataset)
        result = {
            "overall": metric_block(frame, scores),
            "by_generator": {},
            "by_real_source": {},
            "threshold": 0.5,
            "primary_metric": "accuracy",
            "checkpoint_epoch": best["epoch"],
            "checkpoint_step": best.get("step"),
            "selection_metric": "validation_accuracy_at_0.5",
            "checkpoint_validation_accuracy": best["validation_accuracy"],
        }
        for generator in sorted(frame.loc[frame.label.eq(1), "generator"].unique()):
            mask = frame.label.eq(1) & frame.generator.eq(generator)
            result["by_generator"][generator] = {"n": int(mask.sum()), "ai_recall": float((scores[mask] >= 0.5).mean())}
        for source in sorted(frame.loc[frame.label.eq(0), "source"].unique()):
            mask = frame.label.eq(0) & frame.source.eq(source)
            result["by_real_source"][source] = {"n": int(mask.sum()), "false_positive_rate": float((scores[mask] >= 0.5).mean())}
        write_json(out / f"{split}_metrics.json", result)
        columns = ["image_name", "label", "source", "generator"]
        predictions = frame[columns].copy()
        predictions["s_score"] = scores
        predictions["s_pred"] = (scores >= 0.5).astype(int)
        predictions.to_csv(out / f"{split}_predictions.csv", index=False)
        display_table(pd.Series(result["overall"], name=split).to_frame())


if __name__ == "__main__":
    main()
