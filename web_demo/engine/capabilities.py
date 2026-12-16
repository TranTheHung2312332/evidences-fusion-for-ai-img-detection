from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path

import torch

from src.common import resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir

MODEL_CATALOG = [
    {
        "id": "rc",
        "name": "Multi-Head Residual Correction (RC)",
        "weight_file": "rc.pt",
        "requires": ["s", "f", "p"],
        "optional_s": True,
        "optional_p": True,
        "val_acc": 0.9128,
        "recommended": True,
        "description": "Freezes SFP fusion and applies 4-head cross-attention residual correction over S and P tokens with null-gate abstention.",
    },
    {
        "id": "rcca",
        "name": "Routed Coalition Cross-Attention (RCCA)",
        "weight_file": "rcca.pt",
        "requires": ["modernbert"],
        "optional_s": True,
        "optional_f": True,
        "optional_p": True,
        "val_acc": 0.8824,
        "recommended": False,
        "description": "TEF architecture using routed ModernBERT attention across S, F, P and 7 coalition pool tokens.",
    },
    {
        "id": "sfp",
        "name": "MLP Late Fusion (S+F+P)",
        "weight_file": "sfp.pt",
        "requires": ["s", "f", "p"],
        "optional_s": True,
        "optional_p": True,
        "val_acc": 0.8700,
        "recommended": False,
        "description": "Base late-fusion MLP combining Semantic, Forensic, and Provenance projections.",
    },
    {
        "id": "scca",
        "name": "Separate Coalition Cross-Attention (SCCA)",
        "weight_file": "scca.pt",
        "requires": ["modernbert"],
        "optional_s": True,
        "optional_f": True,
        "optional_p": True,
        "val_acc": 0.8628,
        "recommended": False,
        "description": "TEF architecture encoding each available coalition separately via TokenPooler + DEC cross-attention.",
    },
    {
        "id": "s",
        "name": "Semantic Only (S — DeBERTa)",
        "weight_file": "s.pt",
        "requires": ["s"],
        "val_acc": 0.8168,
        "recommended": False,
        "description": "Classifies VLM semantic inspection reports using fine-tuned DeBERTa-v3-xsmall head.",
    },
    {
        "id": "p",
        "name": "Provenance Only (P — DeBERTa)",
        "weight_file": "p.pt",
        "requires": ["p"],
        "val_acc": 0.6028,
        "recommended": False,
        "description": "Classifies normalized EXIF/XMP/DNG/C2PA [PROVENANCE] JSON blocks.",
    },
    {
        "id": "f",
        "name": "Forensic Only (F — SPAI Zero-Shot)",
        "weight_file": "spai.pth",
        "requires": ["f"],
        "val_acc": None,
        "recommended": False,
        "description": "Zero-shot spectral/patch forensic vision backbone (SPAI).",
    },
]


def _can_import(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def _hf_weights_cached(hf_cache: Path, repo_dir_name: str) -> bool:
    snapshots = hf_cache / repo_dir_name / "snapshots"
    if not snapshots.is_dir():
        return False
    for snap in snapshots.iterdir():
        if not snap.is_dir():
            continue
        for fname in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if (snap / fname).is_file():
                return True
    return False


def inspect_capabilities(root: Path | None = None, demo_dir: Path | None = None) -> dict:
    """Return full status of weights, SPAI availability, metadata tools, VLM key, and device."""
    resolved_root = resolve_root(root)
    weight_dir = resolve_weight_dir(resolved_root)
    data_dir = resolve_data_dir(resolved_root)
    expt_dir = resolve_experiments_dir(resolved_root)
    spai_repo = (demo_dir / ".cache" / "spai_repo") if demo_dir else (resolved_root / "web_demo" / ".cache" / "spai_repo")

    spai_weights = weight_dir / "spai.pth"
    spai_deps = {mod: _can_import(mod) for mod in ("yacs", "timm", "einops", "scipy", "ftfy", "regex")}
    spai_ready = spai_weights.is_file() and (spai_repo / "spai").is_dir() and all(spai_deps.values())

    env_api_key_present = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    models = []
    for entry in MODEL_CATALOG:
        weight_path = weight_dir / entry["weight_file"]
        if entry["id"] == "rc" and not weight_path.is_file() and (weight_dir / "rc" / "rc.pt").is_file():
            weight_path = weight_dir / "rc" / "rc.pt"
        weight_exists = weight_path.is_file()

        missing_reasons = []
        if not weight_exists:
            missing_reasons.append(f"Missing checkpoint: {entry['weight_file']}")
        if entry["id"] in ("rc", "sfp"):
            if not (weight_dir / "s.pt").is_file():
                missing_reasons.append("Missing s.pt encoder")
            if not (weight_dir / "p.pt").is_file():
                missing_reasons.append("Missing p.pt encoder")
            if not spai_ready:
                missing_reasons.append("SPAI (F) not configured locally")
        if entry["id"] == "f" and not spai_ready:
            if not weight_exists:
                missing_reasons.append("Run python web_demo/setup_spai.py to download spai.pth")
            elif not all(spai_deps.values()):
                missing_reasons.append(
                    "Missing SPAI deps: " + ", ".join(k for k, ok in spai_deps.items() if not ok)
                )

        # RC/SFP can still run with zero-F fallback if user enables it or via cache match,
        # while RCCA/SCCA can run even if F is unavailable (using S and/or P coalitions).
        ready = weight_exists and (entry["id"] not in ("f",) or spai_ready)
        if entry["id"] in ("rc", "sfp") and (not (weight_dir / "s.pt").is_file() or not (weight_dir / "p.pt").is_file()):
            ready = False

        models.append(
            {
                **entry,
                "weight_exists": weight_exists,
                "weight_path": str(weight_path),
                "ready": ready,
                "needs_spai": entry["id"] in ("f", "sfp", "rc"),
                "spai_ready": spai_ready,
                "missing_reasons": missing_reasons,
            }
        )

    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    return {
        "root": str(resolved_root),
        "weight_dir": str(weight_dir),
        "data_dir": str(data_dir),
        "experiments_dir": str(expt_dir),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else None,
        "branches": {
            "f_spai": {
                "ready": spai_ready,
                "weights_present": spai_weights.is_file(),
                "repo_present": (spai_repo / "spai").is_dir(),
                "deps": spai_deps,
                "setup_cmd": "python web_demo/setup_spai.py",
            },
            "s_vlm": {
                "env_api_key_present": env_api_key_present,
                "deberta_cached": _hf_weights_cached(hf_cache, "models--microsoft--deberta-v3-xsmall"),
                "modernbert_cached": _hf_weights_cached(hf_cache, "models--answerdotai--ModernBERT-base"),
            },
            "p_provenance": {
                "ready": True,
                "exiftool_available": shutil.which("exiftool") is not None,
                "c2pa_python_available": _can_import("c2pa"),
                "pil_fallback_ready": True,
            },
        },
        "benchmark_cache_available": (data_dir / "raw" / "metadata" / "test.csv").is_file()
        or (data_dir / "raw" / "metadata" / "validation.csv").is_file(),
        "models": models,
    }
