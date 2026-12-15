"""Build the training cache shared by forensic, fusion and TEF pipelines."""

from __future__ import annotations

import io
import json
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from src.common import write_json
from src.spai_utils import F_DIM, SPAI_DEFAULT_REVISION, SRS_NAMES, infer_spai_image, load_spai_model

COCO_AI_REPO = "NasrinImp/COCO_AI"
COCO_AI_REVISION = "f30468bcfcfbfe5a38795218908eddd7c747d40e"
COCO_AI_PAIRS = 10017
TRAIN_CHUNK_PAIRS = 32


def _source_rows(repo: str, revision: str, columns: tuple[str, ...], cache_dir: Path):
    from huggingface_hub import snapshot_download
    from pyarrow.parquet import ParquetFile

    snapshot = Path(
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
            allow_patterns=["data/train-*.parquet"],
            cache_dir=str(cache_dir),
            max_workers=4,
        )
    )

    for shard in sorted((snapshot / "data").glob("train-*.parquet")):
        with shard.open("rb") as stream:
            parquet = ParquetFile(stream)
            for batch in parquet.iter_batches(batch_size=8, columns=list(columns)):
                yield from batch.to_pylist()


def _chunk_ready(path: Path, ids: np.ndarray, column_count: int, require_srs: bool) -> bool:
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as chunk:
        shape = (len(ids), column_count)
        same_ids = np.array_equal(chunk["pair_ids"], ids)
        same_shape = chunk["features"].shape == (*shape, F_DIM)
        if not same_ids or not same_shape:
            raise ValueError(f"Training cache has unexpected pair IDs or feature shape: {path}")
        if "srs_summary" in chunk:
            if chunk["srs_summary"].shape != (*shape, len(SRS_NAMES)):
                raise ValueError(f"Training cache has unexpected SRS shape: {path}")
            if "srs_names" in chunk and not np.array_equal(chunk["srs_names"], SRS_NAMES):
                raise ValueError(f"Training cache has unexpected SRS order: {path}")
            return True
        return not require_srs


def _write_chunk(path: Path, ids: np.ndarray, features: np.ndarray, srs: np.ndarray) -> None:
    file = NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            np.savez(file, pair_ids=ids, features=features, srs_summary=srs, srs_names=SRS_NAMES)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_train_forensic_cache(
    cache_dir: Path,
    *,
    repo: str,
    revision: str,
    columns: tuple[str, ...],
    pairs: int,
    weights_path: Path,
    work_dir: Path,
    spai_root: Path,
    output_dir: Path,
    device: torch.device,
    spai_revision: str = SPAI_DEFAULT_REVISION,
    patch_batch_size: int = 8,
    download_weights: bool = False,
    require_srs: bool = True,
) -> list[Path]:
    """Reuse compatible chunks and generate missing ones from the pinned train split."""
    manifest_path = cache_dir / "manifest.json"
    expected = {
        "repo": repo,
        "revision": revision,
        "spai_commit": spai_revision,
        "columns": list(columns),
        "pairs": pairs,
        "chunk_pairs": TRAIN_CHUNK_PAIRS,
        "feature_dim": F_DIM,
    }
    starts = range(0, pairs, TRAIN_CHUNK_PAIRS)
    paths = [cache_dir / "chunks" / f"{start:05d}.npz" for start in starts]
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if weights_path.is_file():
            expected["spai_checkpoint_bytes"] = weights_path.stat().st_size
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Training cache manifest does not match this extraction: {manifest_path}")
    elif any(path.exists() for path in paths):
        raise FileNotFoundError(f"Training cache manifest missing: {manifest_path}")

    pending = {
        start for start, path in zip(starts, paths)
        if not _chunk_ready(
            path,
            np.arange(start, min(start + TRAIN_CHUNK_PAIRS, pairs)),
            len(columns),
            require_srs,
        )
    }
    if not pending:
        return paths

    bundle = load_spai_model(
        spai_root,
        weights_path,
        output_dir,
        device,
        revision=spai_revision,
        download_if_missing=download_weights,
    )
    if not manifest_path.is_file():
        expected["spai_checkpoint_bytes"] = weights_path.stat().st_size
        write_json(manifest_path, expected)
    else:
        checkpoint_size = weights_path.stat().st_size
        if manifest.get("spai_checkpoint_bytes") != checkpoint_size:
            raise ValueError(f"SPAI weights do not match the training cache: {manifest_path}")

    (cache_dir / "chunks").mkdir(parents=True, exist_ok=True)
    rows = _source_rows(repo, revision, columns, work_dir / "hf_coco_ai")
    max_pending = max(pending)
    with closing(rows), tqdm(total=len(pending), desc="Cache F train", unit="chunk") as progress:
        for start, path in zip(starts, paths):
            ids = np.arange(start, min(start + TRAIN_CHUNK_PAIRS, pairs))
            batch = list(islice(rows, len(ids)))
            if len(batch) != len(ids):
                raise ValueError(f"COCO_AI train ended before pair {ids[-1]}.")
            if start not in pending:
                continue

            features = np.empty((len(ids), len(columns), F_DIM), dtype=np.float32)
            srs = np.empty((len(ids), len(columns), len(SRS_NAMES)), dtype=np.float32)
            for i, row in enumerate(batch):
                for j, column in enumerate(columns):
                    with Image.open(io.BytesIO(row[column]["bytes"])) as image:
                        logit, embedding, summary = infer_spai_image(
                            image, *bundle, device, patch_batch_size=patch_batch_size
                        )
                    features[i, j, :-1] = embedding
                    features[i, j, -1] = logit
                    srs[i, j] = summary
            _write_chunk(path, ids, features, srs)
            progress.update()
            if start == max_pending:
                break
    return paths
