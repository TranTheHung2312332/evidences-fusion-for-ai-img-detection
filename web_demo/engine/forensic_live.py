from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.spai_utils import F_DIM, SPAI_DEFAULT_REVISION, SRS_NAMES, decode_image, infer_spai_image, load_spai_model
from src.tef_common import forensic_text


class ForensicUnavailableError(RuntimeError):
    """Raised when SPAI checkpoint, repo, or dependencies are missing."""


class ForensicExtractor:
    """Lazy-loaded frozen SPAI backbone producing `(logit, embedding[1096], srs[6])`."""

    def __init__(self, weight_dir: Path, demo_dir: Path, device: torch.device):
        self.weight_dir = weight_dir
        self.demo_dir = demo_dir
        self.device = device
        self.spai_root = demo_dir / ".cache" / "spai_repo"
        self.spai_out = demo_dir / ".cache" / "spai_out"
        self.weights_path = weight_dir / "spai.pth"
        self._bundle = None

    def check_ready(self) -> tuple[bool, str | None]:
        if not self.weights_path.is_file():
            return False, f"Missing SPAI checkpoint at {self.weights_path}. Run `python web_demo/setup_spai.py`."
        if not (self.spai_root / "spai").is_dir():
            return False, f"Missing SPAI repository at {self.spai_root}. Run `python web_demo/setup_spai.py`."
        missing = []
        for mod in ("yacs", "timm", "einops", "scipy", "ftfy", "regex"):
            try:
                __import__(mod)
            except Exception:
                missing.append(mod)
        if missing:
            return False, f"Missing Python packages for SPAI: {', '.join(missing)}. Run `python web_demo/setup_spai.py`."
        return True, None

    def ensure_loaded(self) -> None:
        if self._bundle is not None:
            model, _, _ = self._bundle
            model.to(self.device)
            return
        ready, reason = self.check_ready()
        if not ready:
            raise ForensicUnavailableError(reason)
        self.spai_out.mkdir(parents=True, exist_ok=True)
        self._bundle = load_spai_model(
            self.spai_root,
            self.weights_path,
            self.spai_out,
            self.device,
            revision=SPAI_DEFAULT_REVISION,
            download_if_missing=False,
        )

    def offload_to_cpu(self) -> None:
        if self._bundle is not None and self.device.type == "cuda":
            model, _, _ = self._bundle
            model.to("cpu")
            torch.cuda.empty_cache()

    def extract(self, image_path: Path, patch_batch_size: int = 8) -> dict[str, Any]:
        self.ensure_loaded()
        model, cfg, captured = self._bundle
        image = decode_image(image_path)
        try:
            logit, embedding, srs = infer_spai_image(
                image, model, cfg, captured, self.device, patch_batch_size=patch_batch_size
            )
        finally:
            image.close()

        f_vec = np.concatenate((embedding.astype(np.float32), np.array([logit], dtype=np.float32)))
        assert f_vec.shape == (F_DIM,)
        prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(logit)))))
        srs_dict = {str(name): float(val) for name, val in zip(SRS_NAMES, srs)}
        return {
            "available": True,
            "logit": float(logit),
            "prob": float(prob),
            "f_vec": f_vec,
            "srs_summary": srs.astype(np.float32),
            "srs_named": srs_dict,
            "forensic_text": forensic_text(logit, srs),
        }
