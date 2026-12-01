from __future__ import annotations

import contextlib
import io
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SPAI_REPO_URL = "https://github.com/mever-team/spai.git"
SPAI_DEFAULT_REVISION = "8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4"
SPAI_WEIGHTS_GDRIVE_ID = "1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI"
F_DIM = 1097
SRS_NAMES = np.array(
    [
        "srs_orig_low_mean",
        "srs_orig_low_std",
        "srs_orig_high_mean",
        "srs_orig_high_std",
        "srs_low_high_mean",
        "srs_low_high_std",
    ]
)


def decode_image(path: str | Path) -> Image.Image:
    """Decode an image file (including `.dng` RAW via rawpy) as RGB PIL Image."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".dng":
        import rawpy

        with rawpy.imread(str(file_path)) as raw:
            return Image.fromarray(raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=8))
    with Image.open(file_path) as image:
        return image.convert("RGB")


def ensure_spai_repo(spai_root: Path, revision: str = SPAI_DEFAULT_REVISION) -> Path:
    """Clone and checkout the pinned SPAI repository if missing."""
    if not (spai_root / ".git").exists():
        spai_root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", SPAI_REPO_URL, str(spai_root)], check=True)
    subprocess.run(["git", "-C", str(spai_root), "checkout", "-q", revision], check=True)
    return spai_root


def load_spai_model(
    spai_root: Path,
    weights_path: Path,
    output_dir: Path,
    device: torch.device,
    revision: str = SPAI_DEFAULT_REVISION,
    state_dict: dict | None = None,
    download_if_missing: bool = False,
):
    """Build and load frozen SPAI model with embedding + SRS hooks."""
    ensure_spai_repo(spai_root, revision=revision)
    if state_dict is None and not weights_path.is_file():
        if not download_if_missing:
            raise FileNotFoundError(f"SPAI weights not found: {weights_path}")
        import gdown

        weights_path.parent.mkdir(parents=True, exist_ok=True)
        if not gdown.download(id=SPAI_WEIGHTS_GDRIVE_ID, output=str(weights_path), quiet=False):
            raise RuntimeError("Failed to download SPAI checkpoint")

    if not hasattr(np, "float"):
        np.float = float
    if str(spai_root) not in sys.path:
        sys.path.insert(0, str(spai_root))

    from spai.config import get_config
    from spai.models import build_cls_model
    from spai.utils import load_pretrained

    cfg = get_config(
        {
            "cfg": str(spai_root / "configs/spai.yaml"),
            "pretrained": str(weights_path) if state_dict is None else "",
            "output": str(output_dir),
            "opts": [],
        }
    )
    model = build_cls_model(cfg)
    logger = logging.getLogger("spai")
    logger.addHandler(logging.NullHandler())
    if state_dict is None:
        with contextlib.redirect_stdout(io.StringIO()):
            load_pretrained(cfg, model, logger, checkpoint_path=weights_path, verbose=False)
    else:
        model.load_state_dict(state_dict)
    model = model.to(device).eval().requires_grad_(False)

    layers = len(cfg.MODEL.VIT.INTERMEDIATE_LAYERS)
    captured: dict[str, object] = {}

    def embedding_hook(_module, _inputs, output):
        captured["embedding"] = output.detach().float().cpu().numpy().reshape(-1)

    def srs_hook(_module, _inputs, output):
        captured.setdefault("srs", []).append(output.detach().float().cpu().numpy()[:, : 6 * layers])

    model.norm.register_forward_hook(embedding_hook)
    model.mfvit.features_processor.register_forward_hook(srs_hook)
    return model, cfg, captured


@torch.inference_mode()
def infer_spai_image(
    image: Image.Image,
    model,
    cfg,
    captured: dict,
    device: torch.device,
    patch_batch_size: int = 8,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run SPAI inference on a PIL Image, returning `(logit, embedding, srs_summary)`."""
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    minimum = int(cfg.DATA.IMG_SIZE)
    h, w = array.shape[:2]
    dh, dw = max(minimum - h, 0), max(minimum - w, 0)
    array = np.pad(array, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2), (0, 0)))
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255).unsqueeze(0).to(device)
    captured.clear()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        output = model([tensor], feature_extraction_batch_size=patch_batch_size)
    logit = float(output.detach().float().cpu().reshape(-1)[0])
    layers = len(cfg.MODEL.VIT.INTERMEDIATE_LAYERS)
    patches = np.concatenate(captured["srs"], axis=0)
    srs = np.array([patches[:, i * layers : (i + 1) * layers].mean() for i in range(6)], dtype=np.float32)
    return logit, captured["embedding"].copy(), srs
