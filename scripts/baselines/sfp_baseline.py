"""Semantic + Forensic + Provenance (SFP) MLP fusion baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.common import resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir
from src.mlp_fusion import run_mlp_baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval SFP MLP fusion baseline.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--weight-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    run_mlp_baseline(
        "sfp",
        root=root,
        data_dir=resolve_data_dir(root),
        weight_dir=resolve_weight_dir(root, args.weight_dir),
        expt_dir=resolve_experiments_dir(root),
        mode=args.mode,
        resume=args.resume,
        splits=tuple(args.splits),
    )


if __name__ == "__main__":
    main()
