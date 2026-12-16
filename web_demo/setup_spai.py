"""Helper script to set up SPAI (Forensic branch F) for live image inference."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import resolve_root, resolve_weight_dir
from src.spai_utils import SPAI_DEFAULT_REVISION, SPAI_WEIGHTS_GDRIVE_ID, ensure_spai_repo

REQUIRED_SPAI_PACKAGES = {
    "yacs": "yacs>=0.1.8",
    "timm": "timm>=0.9.16",
    "einops": "einops>=0.6.1",
    "scipy": "scipy>=1.10",
    "ftfy": "ftfy>=6.1",
    "regex": "regex>=2023.0",
    "gdown": "gdown>=5.0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install SPAI runtime dependencies and download weight/spai.pth.")
    parser.add_argument("--root", type=Path, default=None, help="Project root directory.")
    parser.add_argument("--weight-dir", type=Path, default=None, help="Directory to store spai.pth.")
    parser.add_argument("--skip-pip", action="store_true", help="Skip installing missing pip packages.")
    parser.add_argument("--skip-c2pa", action="store_true", help="Skip optional c2pa-python install.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip pre-downloading HuggingFace DeBERTa weights.")
    return parser.parse_args()


def missing_packages() -> list[str]:
    missing = []
    for mod, pkg in REQUIRED_SPAI_PACKAGES.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    return missing


def main() -> None:
    args = parse_args()
    root = resolve_root(args.root)
    weight_dir = resolve_weight_dir(root, args.weight_dir)
    spai_repo = DEMO_DIR / ".cache" / "spai_repo"
    spai_weights = weight_dir / "spai.pth"

    if not args.skip_pip:
        to_install = missing_packages()
        if not args.skip_c2pa:
            try:
                __import__("c2pa")
            except ImportError:
                to_install.append("c2pa-python>=0.37.0")
        if to_install:
            print("Installing packages:", ", ".join(to_install))
            subprocess.run([sys.executable, "-m", "pip", "install", *to_install], check=True)
        else:
            print("All required Python packages are already installed.")

    print(f"Ensuring SPAI repository at {spai_repo} (rev {SPAI_DEFAULT_REVISION[:8]})...")
    ensure_spai_repo(spai_repo, revision=SPAI_DEFAULT_REVISION)

    if not spai_weights.is_file():
        import gdown

        spai_weights.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading SPAI checkpoint to {spai_weights}...")
        if not gdown.download(id=SPAI_WEIGHTS_GDRIVE_ID, output=str(spai_weights), quiet=False):
            raise RuntimeError("Failed to download weight/spai.pth via gdown.")
    else:
        print(f"SPAI weights already present: {spai_weights}")

    if not args.skip_hf:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        s_ckpt_path = weight_dir / "s.pt"
        if s_ckpt_path.is_file():
            import torch

            rcfg = torch.load(s_ckpt_path, map_location="cpu", weights_only=True)["run_config"]
            print(f"Ensuring HuggingFace cache for {rcfg['model']} (rev {rcfg.get('model_revision')})...")
            AutoTokenizer.from_pretrained(rcfg["model"], revision=rcfg.get("model_revision"))
            AutoModelForSequenceClassification.from_pretrained(
                rcfg["model"], revision=rcfg.get("model_revision"), num_labels=2
            )

    print("SPAI + HF setup complete.")


if __name__ == "__main__":
    main()
