"""Multi-Head Residual Correction ablation study across 10 seeds and 7 configurations."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.common import resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir
from src.rc_common import CorrectionConfig, Run, run_rc_experiment

SEEDS = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)
FULL = CorrectionConfig()
CONFIGURATIONS = {
    "full": FULL,
    "single-head": replace(FULL, label="single-head", heads=1),
    "random-init": replace(FULL, label="random init", orthogonal_init=False),
    "delta-s-ablation": replace(FULL, label="delta S ablation", branches=("p",)),
    "delta-p-ablation": replace(FULL, label="delta P ablation", branches=("s",)),
    "non-linear-delta-ablation": replace(FULL, label="non-linear delta ablation", direct_context=True),
    "null-token-ablation": replace(FULL, label="null token ablation", use_null=False),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate/summarize RC ablation runs.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval", "summary"), default="train")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    expt_dir = resolve_experiments_dir(root)

    expt_out = expt_dir / ("rc_ablation_eval" if args.mode == "eval" else "rc_ablation")
    weight_root = weight_dir / "rc_ablation"
    runs = [
        Run(
            name=name,
            seed=seed,
            config=cfg,
            output=expt_out / "seeds" / f"seed_{seed}" / name,
            weights=weight_root / "seeds" / f"seed_{seed}" / name / "rc.pt",
        )
        for seed in SEEDS
        for name, cfg in CONFIGURATIONS.items()
    ]
    run_rc_experiment(
        runs,
        data_dir=data_dir,
        weight_dir=weight_dir,
        summary_out=expt_out / "summary",
        mode=args.mode,
        resume=not args.no_resume,
        is_ablation=True,
    )


if __name__ == "__main__":
    main()
