"""Multi-Head Residual Correction (RC) baseline (seed 42)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.common import (
    add_experiment_args,
    experiment_output_dir,
    resolve_data_dir,
    resolve_experiments_dir,
    resolve_root,
    resolve_weight_dir,
)
from src.rc_common import CorrectionConfig, Run, run_rc_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate/summarize Multi-Head Residual Correction baseline.")
    add_experiment_args(parser, extra_modes=("summary",))
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    data_dir = resolve_data_dir(root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    expt_dir = resolve_experiments_dir(root)

    out_dir = experiment_output_dir(expt_dir, "rc", args.mode)
    run = Run(
        name="full",
        seed=42,
        config=CorrectionConfig(),
        output=out_dir,
        weights=weight_dir / "rc" / "rc.pt",
    )
    run_rc_experiment(
        [run],
        data_dir=data_dir,
        weight_dir=weight_dir,
        summary_out=out_dir / "summary",
        mode=args.mode,
        resume=not args.no_resume,
        is_ablation=False,
    )


if __name__ == "__main__":
    main()
