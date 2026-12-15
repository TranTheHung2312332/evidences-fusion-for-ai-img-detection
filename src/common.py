from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

try:
    from IPython.display import display as _ipython_display
except ImportError:  # pragma: no cover
    _ipython_display = None


REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_root(root: str | Path | None = None) -> Path:
    """Resolve the project root directory (defaults to repository root)."""
    if root is not None:
        return Path(root).expanduser().resolve()
    env_root = os.environ.get("DETECT_AI_ROOT") or os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return REPO_ROOT


def resolve_weight_dir(root: Path, weight_dir: str | Path | None = None) -> Path:
    """Resolve the model weights directory, preferring `weight/` with fallback to `weights/`."""
    if weight_dir is not None:
        return Path(weight_dir).expanduser().resolve()
    env_weight = os.environ.get("DETECT_AI_WEIGHT_DIR")
    if env_weight:
        return Path(env_weight).expanduser().resolve()
    preferred = root / "weight"
    legacy = root / "weights"
    if legacy.is_dir() and not any(preferred.rglob("*.pt*")) and any(legacy.rglob("*.pt*")):
        return legacy
    return preferred


def resolve_data_dir(root: Path, data_dir: str | Path | None = None) -> Path:
    """Resolve the datasets directory."""
    if data_dir is not None:
        return Path(data_dir).expanduser().resolve()
    env_data = os.environ.get("DETECT_AI_DATA_DIR")
    if env_data:
        return Path(env_data).expanduser().resolve()
    return root / "datasets"


def resolve_experiments_dir(root: Path, out_dir: str | Path | None = None) -> Path:
    """Resolve the experiments output directory."""
    if out_dir is not None:
        return Path(out_dir).expanduser().resolve()
    env_out = os.environ.get("DETECT_AI_EXPERIMENTS_DIR")
    if env_out:
        return Path(env_out).expanduser().resolve()
    return root / "experiments"


def add_experiment_args(
    parser: argparse.ArgumentParser,
    *,
    default_mode: str = "train",
    extra_modes: tuple[str, ...] = (),
) -> None:
    """Add the common CLI flags for checkpoint-based experiments."""
    parser.add_argument("--root", type=Path, help="Project root directory.")
    parser.add_argument("--weight-dir", type=Path, help="Directory containing model checkpoints.")
    parser.add_argument("--mode", choices=("train", "eval", *extra_modes), default=default_mode)


def experiment_output_dir(experiments_dir: Path, name: str, mode: str) -> Path:
    """Keep reports from saved-checkpoint evaluation apart from training outputs."""
    folder = f"{name}_eval" if mode == "eval" else name
    return experiments_dir / folder


def display_table(obj) -> None:
    """Display a DataFrame/Series in notebooks or print cleanly in terminal."""
    if _ipython_display is not None and "JPY_PARENT_PID" in os.environ:
        _ipython_display(obj)
    elif hasattr(obj, "to_string"):
        print(obj.to_string())
    else:
        print(obj)


def seed_all(seed: int = 42) -> None:
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name: str | None = None) -> torch.device:
    """Return requested torch device or CUDA if available."""
    if device_name:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_json(path: str | Path, value) -> None:
    """Atomically write JSON with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def write_csv(path: str | Path, frame, index: bool = False) -> None:
    """Atomically write a pandas DataFrame to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    frame.to_csv(tmp, index=index)
    os.replace(tmp, target)


def atomic_torch_save(payload, target: str | Path) -> None:
    """Atomically save a PyTorch checkpoint via a temporary file in the target directory."""
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dst.parent, prefix=f".{dst.stem}_", suffix=".tmp", delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def file_hash(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(state: dict, config: dict) -> str:
    """Compute deterministic SHA-256 hash of a model state dict and signature config."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def stage_copy(src: str | Path, dst: str | Path) -> Path:
    """Copy a file atomically to destination."""
    src_path, dst_path = Path(src), Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".tmp")
    shutil.copyfile(src_path, tmp)
    os.replace(tmp, dst_path)
    return dst_path
