from __future__ import annotations

import csv
import hashlib
import json
import math
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.common import get_device, resolve_data_dir, resolve_experiments_dir, resolve_root, resolve_weight_dir
from src.mlp_fusion import MLPFusion
from src.provenance import effective_to_text, natural_to_effective, pool_provenance
from src.rc_common import CorrectionConfig, ResidualCorrectionFusion, SFPFusion
from src.spai_utils import F_DIM, SRS_NAMES
from src.tef_common import (
    COALITIONS,
    DEFAULT_INSTRUCTION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    RoutedCoalitionHead,
    RoutedInputBuilder,
    TokenBatchEncoder,
    TokenPooler,
    allowed_attention,
    coalition_texts,
    forensic_text,
    make_coalition_routing_table,
)
from web_demo.engine.capabilities import inspect_capabilities
from web_demo.engine.forensic_live import ForensicExtractor, ForensicUnavailableError
from web_demo.engine.provenance_live import extract_live_provenance
from web_demo.engine.semantic_live import DEFAULT_VLM_MODEL, generate_semantic_report


def _from_pretrained_local_first(loader_fn, *args, **kwargs):
    """Try loading from local HF cache first to avoid slow network retries when cached."""
    try:
        return loader_fn(*args, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(*args, local_files_only=False, **kwargs)


class ProvenanceClassifier(nn.Module):
    """Exact replica of scripts/baselines/p_baseline.py classifier head."""

    def __init__(self, model_id: str, model_revision: str | None = None):
        super().__init__()
        cfg = _from_pretrained_local_first(AutoConfig.from_pretrained, model_id, revision=model_revision)
        self.encoder = AutoModel.from_config(cfg).float()
        dim = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def embed(self, tokens):
        return pool_provenance(self.encoder, tokens)

    def forward(self, tokens):
        return self.head(self.embed(tokens)).squeeze(-1)


class SCCADECBlock(nn.Module):
    """Exact replica of scripts/tef/scca_baseline.py DECBlock."""

    def __init__(self, head_dim: int = 128, reasoner_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query_norm = nn.LayerNorm(head_dim)
        self.key_norm = nn.LayerNorm(head_dim)
        self.attention = nn.MultiheadAttention(head_dim, reasoner_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(head_dim)
        self.ffn = nn.Sequential(
            nn.Linear(head_dim, 4 * head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * head_dim, head_dim),
        )

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        active = valid.any(dim=1).nonzero(as_tuple=True)[0]
        if active.numel():
            keys = self.key_norm(tokens[active])
            update, _ = self.attention(
                self.query_norm(query[active]), keys, keys, key_padding_mask=~valid[active], need_weights=False
            )
            query = query.index_copy(0, active, query[active] + self.dropout(update))
        return query + self.dropout(self.ffn(self.ffn_norm(query)))


class SCCACoalitionHead(nn.Module):
    """Exact replica of scripts/tef/scca_baseline.py CoalitionHead."""

    def __init__(self, embed_dim: int, head_dim: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.projection = nn.Linear(embed_dim, head_dim)
        self.type_embedding = nn.Parameter(torch.empty(len(COALITIONS), head_dim))
        self.dec = nn.Parameter(torch.empty(1, 1, head_dim))
        nn.init.normal_(self.type_embedding, std=0.02)
        nn.init.normal_(self.dec, std=0.02)
        self.blocks = nn.ModuleList([SCCADECBlock(head_dim, heads, dropout) for _ in range(layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1),
        )

    def forward(self, embeddings: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        tokens = self.projection(embeddings) + self.type_embedding.unsqueeze(0)
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
        query = self.dec.expand(embeddings.shape[0], -1, -1)
        for block in self.blocks:
            query = block(query, tokens, valid)
        return self.classifier(query[:, 0]).squeeze(-1)


class DemoInferencePipeline:
    """Thread-safe lazy model loader & single-image predictor for the web demo."""

    def __init__(self, root: Path | None = None, demo_dir: Path | None = None):
        self.root = resolve_root(root)
        self.demo_dir = demo_dir or (self.root / "web_demo")
        self.data_dir = resolve_data_dir(self.root)
        self.weight_dir = resolve_weight_dir(self.root)
        self.expt_dir = resolve_experiments_dir(self.root)
        self.device = get_device()
        self.lock = threading.Lock()

        self._forensic = ForensicExtractor(self.weight_dir, self.demo_dir, self.device)
        self._sha_index: dict[str, tuple[str, dict]] | None = None
        # Lazy caches for models/tokenizers
        self._s_bundle = None
        self._p_bundle = None
        self._sfp_model = None
        self._rc_bundle = None
        self._mb_bundle = None
        self._rcca_bundle = None
        self._scca_bundle = None

    def capabilities(self) -> dict[str, Any]:
        return inspect_capabilities(self.root, self.demo_dir)

    def _free_heavy_gpu(self, keep: str) -> None:
        """Keep GPU memory clean on 4GB laptops when switching between SPAI, DeBERTa, and ModernBERT."""
        if self.device.type != "cuda":
            return
        if keep != "f":
            self._forensic.offload_to_cpu()
        if keep != "tef":
            if self._mb_bundle is not None:
                self._mb_bundle["backbone"].to("cpu")
            if self._rcca_bundle is not None:
                self._rcca_bundle["pool_tokens"] = self._rcca_bundle["pool_tokens"].to("cpu")
                self._rcca_bundle["head"].to("cpu")
            if self._scca_bundle is not None:
                self._scca_bundle["pooler"].to("cpu")
                self._scca_bundle["head"].to("cpu")
        if keep not in ("s", "p", "sfp", "rc"):
            if self._s_bundle is not None:
                self._s_bundle["model"].to("cpu")
            if self._p_bundle is not None:
                self._p_bundle["model"].to("cpu")
        torch.cuda.empty_cache()

    def _get_sha_index(self) -> dict[str, tuple[str, dict]]:
        if self._sha_index is not None:
            return self._sha_index
        index: dict[str, tuple[str, dict]] = {}
        for split in ("validation", "test"):
            csv_path = self.data_dir / "raw" / "metadata" / f"{split}.csv"
            if csv_path.is_file():
                with csv_path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        sha = (row.get("sha256") or "").strip().lower()
                        if sha:
                            index[sha] = (split, row)
        self._sha_index = index
        return index

    def _lookup_cached_benchmark(self, sha256_hex: str) -> dict[str, Any] | None:
        match = self._get_sha_index().get(sha256_hex.lower())
        if not match:
            return None
        split, meta = match
        image_name = meta["image_name"]
        result: dict[str, Any] = {
            "split": split,
            "image_name": image_name,
            "source": meta.get("source"),
            "generator": meta.get("generator"),
            "label": int(meta["label"]) if str(meta.get("label", "")).isdigit() else None,
        }

        # F features
        f_npz = self.data_dir / "features" / "f" / split / "features.npz"
        if f_npz.is_file():
            with np.load(f_npz, allow_pickle=False) as saved:
                names = saved["image_names"].tolist()
                if image_name in names:
                    idx = names.index(image_name)
                    logit = float(saved["logits"][idx])
                    emb = saved["embeddings"][idx].astype(np.float32)
                    srs = saved["srs_summary"][idx].astype(np.float32)
                    result["f"] = {
                        "available": True,
                        "logit": logit,
                        "prob": 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit)))),
                        "f_vec": np.concatenate((emb, np.array([logit], dtype=np.float32))),
                        "srs_summary": srs,
                        "srs_named": {str(n): float(v) for n, v in zip(SRS_NAMES, srs)},
                        "forensic_text": forensic_text(logit, srs),
                        "cache_source": f"benchmark:{split}",
                    }

        # S report
        s_jsonl = self.data_dir / "features" / "s" / split / "reports.jsonl"
        if s_jsonl.is_file():
            with s_jsonl.open(encoding="utf-8") as handle:
                for line in handle:
                    if image_name in line:
                        rec = json.loads(line)
                        if rec.get("image_name") == image_name:
                            result["s_report"] = rec.get("report")
                            break

        # P natural provenance
        p_jsonl = self.data_dir / "features" / "p" / f"{split}.jsonl"
        if p_jsonl.is_file():
            with p_jsonl.open(encoding="utf-8") as handle:
                for line in handle:
                    if image_name in line:
                        rec = json.loads(line)
                        if rec.get("image_name") == image_name:
                            result["p_record"] = rec
                            break
        return result

    def _ensure_s(self):
        if self._s_bundle is not None:
            self._s_bundle["model"].to(self.device)
            return self._s_bundle
        path = self.weight_dir / "s.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        rcfg = ckpt["run_config"]
        dim = int(ckpt["model"]["pooler.dense.weight"].shape[0])
        try:
            tokenizer = _from_pretrained_local_first(
                AutoTokenizer.from_pretrained, rcfg["model"], revision=rcfg.get("model_revision")
            )
            model = (
                _from_pretrained_local_first(
                    AutoModelForSequenceClassification.from_pretrained,
                    rcfg["model"],
                    revision=rcfg.get("model_revision"),
                    num_labels=2,
                )
                .float()
                .to(self.device)
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {rcfg['model']} weights (ensure internet access once or run `python web_demo/setup_spai.py` to pre-cache HF weights): {exc}"
            ) from exc
        model.load_state_dict(ckpt["model"], strict=False)
        model.eval().requires_grad_(False)
        self._s_bundle = {
            "model": model,
            "tokenizer": tokenizer,
            "max_length": int(rcfg.get("max_length", 512)),
            "dim": dim,
        }
        return self._s_bundle

    def _s_dim_only(self) -> int:
        if self._s_bundle is not None:
            return self._s_bundle["dim"]
        path = self.weight_dir / "s.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        return int(ckpt["model"]["pooler.dense.weight"].shape[0])

    def _ensure_p(self):
        if self._p_bundle is not None:
            self._p_bundle["model"].to(self.device)
            return self._p_bundle
        path = self.weight_dir / "p.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        rcfg = ckpt["run_config"]
        tokenizer = _from_pretrained_local_first(
            AutoTokenizer.from_pretrained, rcfg["model"], revision=rcfg.get("model_revision")
        )
        model = ProvenanceClassifier(rcfg["model"], rcfg.get("model_revision")).to(self.device)
        model.load_state_dict(ckpt["model"])
        model.eval().requires_grad_(False)
        self._p_bundle = {
            "model": model,
            "tokenizer": tokenizer,
            "token_budget": int(rcfg.get("provenance_token_budget", 512)),
            "dim": int(model.encoder.config.hidden_size),
        }
        return self._p_bundle

    def _ensure_sfp(self, s_dim: int, p_dim: int):
        if self._sfp_model is not None:
            self._sfp_model.to(self.device)
            return self._sfp_model
        path = self.weight_dir / "sfp.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = MLPFusion(("s", "f", "p"), {"s": s_dim, "f": F_DIM, "p": p_dim}, use_head_dropout=False).to(self.device)
        model.load_state_dict(ckpt["model"])
        model.eval().requires_grad_(False)
        self._sfp_model = model
        return model

    def _ensure_rc(self, s_dim: int, p_dim: int):
        if self._rc_bundle is not None:
            self._rc_bundle["model"].to(self.device)
            return self._rc_bundle
        path = self.weight_dir / "rc.pt"
        if not path.is_file() and (self.weight_dir / "rc" / "rc.pt").is_file():
            path = self.weight_dir / "rc" / "rc.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        dims = {"s": s_dim, "f": F_DIM, "p": p_dim}
        model = ResidualCorrectionFusion(SFPFusion(dims), dims, CorrectionConfig(), seed=42).to(self.device)
        model.load_state_dict(ckpt["model"])
        model.eval().requires_grad_(False)
        thresholds = ckpt.get("thresholds", {"controlled": 0.5, "raw": 0.5})
        self._rc_bundle = {"model": model, "thresholds": thresholds}
        return self._rc_bundle

    def _ensure_modernbert(self, model_id: str = DEFAULT_MODEL_ID, revision: str = DEFAULT_MODEL_REVISION):
        if self._mb_bundle is not None:
            self._mb_bundle["backbone"].to(self.device)
            return self._mb_bundle
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        tokenizer = _from_pretrained_local_first(
            AutoTokenizer.from_pretrained, model_id, revision=revision, padding_side="right"
        )
        backbone = (
            _from_pretrained_local_first(
                AutoModel.from_pretrained,
                model_id,
                revision=revision,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                reference_compile=False,
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        self._mb_bundle = {"tokenizer": tokenizer, "backbone": backbone, "dtype": dtype}
        return self._mb_bundle

    def _ensure_rcca(self):
        path = self.weight_dir / "rcca.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        rcfg = ckpt["run_config"]
        mb = self._ensure_modernbert(rcfg.get("model", DEFAULT_MODEL_ID), rcfg.get("model_revision", DEFAULT_MODEL_REVISION))
        if self._rcca_bundle is not None:
            self._rcca_bundle["pool_tokens"] = self._rcca_bundle["pool_tokens"].to(self.device)
            self._rcca_bundle["head"].to(self.device)
            return self._rcca_bundle, mb

        dim = mb["backbone"].config.hidden_size
        head = RoutedCoalitionHead(
            dim,
            num_tokens=7,
            dim=int(rcfg.get("head_dim", 128)),
            layers=int(rcfg.get("reasoner_layers", 2)),
            heads=int(rcfg.get("reasoner_heads", 4)),
            dropout=float(rcfg.get("dropout", 0.1)),
        ).to(self.device)
        state = ckpt["model"]
        pool_tokens = state["pool_tokens"].detach().clone().to(self.device)
        head_state = {k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")}
        head.load_state_dict(head_state)
        head.eval().requires_grad_(False)

        thresh_path = self.expt_dir / "rcca" / "validation_threshold.json"
        val_thresh = 0.6203
        if thresh_path.is_file():
            val_thresh = float(json.loads(thresh_path.read_text(encoding="utf-8")).get("threshold", val_thresh))

        self._rcca_bundle = {
            "pool_tokens": pool_tokens,
            "head": head,
            "routing_table": make_coalition_routing_table().to(self.device),
            "builder": RoutedInputBuilder(
                mb["tokenizer"],
                rcfg.get("instruction", DEFAULT_INSTRUCTION),
                max_length=int(rcfg.get("max_length", 16384)),
                cache_capacity=64,
            ),
            "p_budget": int(rcfg.get("provenance_token_budget", 512)),
            "instruction": rcfg.get("instruction", DEFAULT_INSTRUCTION),
            "threshold": val_thresh,
        }
        return self._rcca_bundle, mb

    def _ensure_scca(self):
        path = self.weight_dir / "scca.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        rcfg = ckpt["run_config"]
        mb = self._ensure_modernbert(rcfg.get("model", DEFAULT_MODEL_ID), rcfg.get("model_revision", DEFAULT_MODEL_REVISION))
        if self._scca_bundle is not None:
            self._scca_bundle["pooler"].to(self.device)
            self._scca_bundle["head"].to(self.device)
            return self._scca_bundle, mb

        dim = mb["backbone"].config.hidden_size
        pooler = TokenPooler(dim, int(rcfg.get("pool_dim", 128))).to(self.device)
        pooler.load_state_dict(ckpt["pooler"])
        pooler.eval().requires_grad_(False)

        head = SCCACoalitionHead(
            dim,
            head_dim=int(rcfg.get("head_dim", 128)),
            layers=int(rcfg.get("reasoner_layers", 2)),
            heads=int(rcfg.get("reasoner_heads", 4)),
            dropout=float(rcfg.get("dropout", 0.1)),
        ).to(self.device)
        head.load_state_dict(ckpt["model"])
        head.eval().requires_grad_(False)

        thresh_path = self.expt_dir / "scca" / "fusion" / "validation_threshold.json"
        val_thresh = 0.5809
        if thresh_path.is_file():
            val_thresh = float(json.loads(thresh_path.read_text(encoding="utf-8")).get("threshold", val_thresh))

        encoder = TokenBatchEncoder(
            mb["backbone"],
            mb["tokenizer"],
            rcfg.get("instruction", DEFAULT_INSTRUCTION),
            self.device,
            mb["dtype"],
            max_length=int(rcfg.get("max_length", 16384)),
            encode_batch_size=1,
            encode_token_budget=32768,
            token_cache_mb=64,
            attention_query_chunk=128,
        )
        self._scca_bundle = {
            "pooler": pooler,
            "head": head,
            "encoder": encoder,
            "p_budget": int(rcfg.get("provenance_token_budget", 512)),
            "threshold": val_thresh,
        }
        return self._scca_bundle, mb

    @torch.inference_mode()
    def _encode_s_single(self, report: str | None) -> dict[str, Any]:
        if not report or not report.strip():
            s_dim = self._s_dim_only()
            return {
                "available": False,
                "score": None,
                "pooled": torch.zeros(1, s_dim, dtype=torch.float32, device=self.device),
                "tokens": torch.zeros(1, 1, s_dim, dtype=torch.float32, device=self.device),
                "token_mask": torch.zeros(1, 1, dtype=torch.bool, device=self.device),
            }
        sb = self._ensure_s()
        tokens = sb["tokenizer"](
            [report],
            padding=True,
            truncation=True,
            max_length=sb["max_length"],
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special = tokens.pop("special_tokens_mask").bool()
        attn = tokens["attention_mask"].bool()
        content = attn & ~special
        model_inputs = {k: v.to(self.device) for k, v in tokens.items()}
        hidden = sb["model"].deberta(**model_inputs).last_hidden_state
        pooled = sb["model"].pooler(hidden)
        logits = sb["model"].classifier(pooled)
        prob = float(logits.float().softmax(-1)[0, 1].item())
        length = int(attn[0].sum().item())
        return {
            "available": True,
            "score": prob,
            "pooled": pooled.float(),
            "tokens": hidden[:, :length].float(),
            "token_mask": content[:, :length].to(self.device),
        }

    @torch.inference_mode()
    def _encode_p_single(self, effective: dict, raw_text_override: str | None = None) -> dict[str, Any]:
        pb = self._ensure_p()
        p_dim = pb["dim"]
        text = raw_text_override if raw_text_override is not None else effective_to_text(effective, pb["tokenizer"], pb["token_budget"])
        if not text:
            return {
                "available": False,
                "text": "",
                "score": 0.5,
                "pooled": torch.zeros(1, p_dim, dtype=torch.float32, device=self.device),
                "tokens": torch.zeros(1, 1, p_dim, dtype=torch.float32, device=self.device),
                "token_mask": torch.zeros(1, 1, dtype=torch.bool, device=self.device),
            }
        tokens = pb["tokenizer"](
            [text],
            padding=True,
            truncation=False,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special = tokens.pop("special_tokens_mask").bool()
        attn = tokens["attention_mask"].bool()
        content = attn & ~special
        model_inputs = {k: v.to(self.device) for k, v in tokens.items()}
        hidden = pb["model"].encoder(**model_inputs).last_hidden_state
        mask_f = model_inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
        prob = float(torch.sigmoid(pb["model"].head(pooled))[0].item())
        length = int(attn[0].sum().item())
        return {
            "available": True,
            "text": text,
            "score": prob,
            "pooled": pooled.float(),
            "tokens": hidden[:, :length].float(),
            "token_mask": content[:, :length].to(self.device),
        }

    @torch.inference_mode()
    def _run_rcca(self, s_report: str | None, f_text: str | None, effective_prov: dict) -> dict[str, Any]:
        self._free_heavy_gpu(keep="tef")
        rb, mb = self._ensure_rcca()
        p_text = effective_to_text(effective_prov, mb["tokenizer"], rb["p_budget"])
        parts = (
            "[SEMANTIC]\n" + s_report if s_report else None,
            f_text,
            p_text,
        )
        if not any(part is not None for part in parts):
            return {"status": "skipped", "reason": "No S, F, or P evidence available for RCCA."}
        packed = rb["builder"].pack([parts], self.device)
        backbone = mb["backbone"]
        base = backbone.get_input_embeddings()(packed["input_ids"])
        learned = rb["pool_tokens"][packed["pool_ids"].clamp_min(0)].to(base.dtype)
        selected = (packed["pool_ids"] >= 0) & packed["valid"]
        inputs = torch.where(selected.unsqueeze(-1), learned, base)
        hidden = backbone.embeddings(inputs_embeds=inputs)
        allowed = allowed_attention(packed["groups"], packed["valid"], rb["routing_table"])
        bias = torch.zeros(allowed.shape, device=hidden.device, dtype=hidden.dtype).masked_fill(~allowed, float("-inf"))
        pos_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        ctx = sdpa_kernel(backends=[SDPBackend.MATH]) if self.device.type == "cuda" else nullcontext()
        with ctx:
            for layer in backbone.layers:
                hidden = layer(hidden, attention_mask=bias, sliding_window_mask=bias, position_ids=pos_ids, output_attentions=False)[0]
        hidden = backbone.final_norm(hidden)
        pools = hidden[torch.arange(len(hidden), device=hidden.device).unsqueeze(1), packed["pool_positions"]].float()
        pools = nn.functional.normalize(pools, p=2, dim=-1, eps=1e-08)
        pools = pools.masked_fill(~packed["pool_valid"].unsqueeze(-1), 0.0)
        logit = float(rb["head"](pools, packed["pool_valid"])[0].item())
        prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))
        return {
            "status": "ok",
            "score": prob,
            "threshold_validation": rb["threshold"],
            "active_coalitions": [
                name for name, ok in zip(("S", "F", "P", "SF", "SP", "FP", "SFP"), packed["pool_valid"][0].tolist()) if ok
            ],
        }

    @torch.inference_mode()
    def _run_scca(self, s_report: str | None, f_text: str | None, effective_prov: dict) -> dict[str, Any]:
        self._free_heavy_gpu(keep="tef")
        sb, mb = self._ensure_scca()
        if f_text is None and not s_report and not effective_prov.get("available"):
            return {"status": "skipped", "reason": "No evidence available for SCCA."}

        # coalition_texts expects forensic string; when F is missing, construct available subsets manually
        p_text = effective_to_text(effective_prov, mb["tokenizer"], sb["p_budget"])
        parts = ("[SEMANTIC]\n" + s_report if s_report else None, f_text, p_text)
        c_texts = [
            "\n\n".join(parts[i] for i in members) if all(parts[i] is not None for i in members) else None
            for members in COALITIONS
        ]
        valid_indices = [j for j, t in enumerate(c_texts) if t is not None]
        if not valid_indices:
            return {"status": "skipped", "reason": "No valid coalitions available for SCCA."}
        embed_dim = mb["backbone"].config.hidden_size
        vectors = torch.zeros(1, len(COALITIONS), embed_dim, device=self.device)
        valid = torch.zeros(1, len(COALITIONS), dtype=torch.bool, device=self.device)
        texts_to_encode = [c_texts[j] for j in valid_indices]
        for indices, hidden, mask in sb["encoder"].batches(texts_to_encode):
            pooled = sb["pooler"](hidden, mask)
            for local_idx, vec in zip(indices, pooled):
                col_idx = valid_indices[local_idx]
                vectors[0, col_idx] = vec
                valid[0, col_idx] = True
        logit = float(sb["head"](vectors, valid)[0].item())
        prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))
        return {
            "status": "ok",
            "score": prob,
            "threshold_validation": sb["threshold"],
            "active_coalitions": [
                name for name, ok in zip(("S", "F", "P", "SF", "SP", "FP", "SFP"), valid[0].tolist()) if ok
            ],
        }

    def predict(
        self,
        image_path: Path,
        raw_bytes: bytes,
        *,
        models_to_run: list[str] | None = None,
        semantic_mode: str = "auto",
        manual_report: str = "",
        api_key: str | None = None,
        vlm_model: str = DEFAULT_VLM_MODEL,
        thinking: bool = False,
        threshold_mode: str = "raw",
        threshold_override: float | None = None,
        use_cache_if_matched: bool = False,
        allow_zero_f_fallback: bool = False,
        enable_delta_s: bool = True,
        enable_delta_p: bool = True,
        progress_callback: Callable[[str], None] | None = None,
        semantic_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        if threshold_override is not None and not 0 <= threshold_override <= 1:
            raise ValueError("threshold_override must be between 0 and 1.")

        def report_progress(stage: str) -> None:
            if progress_callback is not None:
                progress_callback(stage)

        report_progress("Đang chờ lượt phân tích...")
        with self.lock:
            selected = models_to_run or ["rc", "rcca", "sfp", "scca", "s", "p", "f"]
            sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
            cached = self._lookup_cached_benchmark(sha256_hex) if use_cache_if_matched else None

            warnings: list[str] = []

            # 1. Provenance Branch (P)
            report_progress("Đang chuẩn bị nhánh Provenance...")
            pb = self._ensure_p() if (self.weight_dir / "p.pt").is_file() else None
            p_tok = pb["tokenizer"] if pb else None
            p_budget = pb["token_budget"] if pb else 512

            if cached and cached.get("p_record"):
                report_progress("Đang nạp Provenance từ benchmark cache...")
                rec = cached["p_record"]
                natural = rec["natural"]
                effective = rec["effective"] if threshold_mode == "controlled" else natural_to_effective(natural)
                prov_info = {
                    "extraction_backend": f"benchmark:{cached['split']}",
                    "natural": natural,
                    "effective": effective,
                    "text": effective_to_text(effective, p_tok, p_budget) if p_tok else None,
                    "available": False,
                    "units": [],
                }
                prov_info["available"] = bool(prov_info["text"])
            else:
                report_progress("Đang trích xuất EXIF/XMP/DNG/C2PA...")
                prov_info = extract_live_provenance(image_path, raw_bytes, p_tokenizer=p_tok, token_budget=p_budget)

            # 2. Semantic Branch (S)
            semantic_report: str | None = None
            semantic_meta: dict[str, Any] = {"source": "skipped", "model_id": None}

            if cached and cached.get("s_report") and semantic_mode in ("auto", "cache"):
                report_progress("Đang nạp Semantic report từ benchmark cache...")
                semantic_report = cached["s_report"]
                semantic_meta = {"source": f"benchmark:{cached['split']}", "model_id": "cached_gemma"}
            elif semantic_mode == "manual":
                report_progress("Đang nạp Semantic report thủ công...")
                if manual_report.strip():
                    semantic_report = manual_report.strip()
                    semantic_meta = {"source": "manual", "model_id": "user_input"}
                else:
                    warnings.append("Manual semantic mode selected, but report text is empty (S treated as unavailable).")
            elif semantic_mode in ("auto", "api", "gemini"):
                try:
                    report_progress(f"Đang tạo Semantic ({vlm_model})...")
                    sem_res = generate_semantic_report(
                        image_path,
                        api_key=api_key,
                        model_id=vlm_model,
                        thinking=thinking,
                        stream_callback=semantic_callback,
                    )
                    semantic_report = sem_res["report"]
                    semantic_meta = {"source": sem_res["source"], "model_id": sem_res["model_id"]}
                except Exception as exc:
                    if semantic_callback:
                        semantic_callback("reset", "")
                    if manual_report.strip():
                        semantic_report = manual_report.strip()
                        semantic_meta = {"source": "manual_fallback", "model_id": "user_input"}
                        warnings.append(
                            f"Semantic failed; manual report used instead: {exc}"
                        )
                    else:
                        warnings.append(f"Semantic (S) skipped: {exc}")
            else:
                report_progress("Đang bỏ qua nhánh Semantic...")

            # 3. Forensic Branch (F — SPAI)
            f_info: dict[str, Any] = {"available": False, "reason": None}
            needs_f = any(m in selected for m in ("f", "sfp", "rc", "rcca", "scca"))
            if needs_f:
                if cached and cached.get("f"):
                    report_progress("Đang nạp Forensic từ benchmark cache...")
                    f_info = cached["f"]
                else:
                    try:
                        report_progress("Đang trích xuất Forensic (SPAI)...")
                        self._free_heavy_gpu(keep="f")
                        f_info = self._forensic.extract(image_path)
                        f_info["cache_source"] = "live_spai"
                    except ForensicUnavailableError as exc:
                        f_info = {"available": False, "reason": str(exc)}
                        warnings.append(str(exc))
                    except Exception as exc:
                        f_info = {"available": False, "reason": f"SPAI extraction failed: {exc}"}
                        warnings.append(f_info["reason"])

            # 4. Encode S & P via DeBERTa branches (only when needed by S, P, SFP, or RC)
            report_progress("Đang mã hóa Semantic/Provenance...")
            self._free_heavy_gpu(keep="rc")
            needs_s_deberta = any(m in selected for m in ("s", "sfp", "rc"))
            needs_p_deberta = any(m in selected for m in ("p", "sfp", "rc"))
            s_error: str | None = None
            p_error: str | None = None
            if needs_s_deberta and (self.weight_dir / "s.pt").is_file():
                try:
                    s_enc = self._encode_s_single(semantic_report)
                except Exception as exc:
                    s_error = f"Failed to load/run S encoder (microsoft/deberta-v3-xsmall): {exc}"
                    warnings.append(s_error)
                    s_enc = {"available": False, "score": None}
            else:
                s_enc = {"available": False, "score": None}

            if needs_p_deberta and pb is not None:
                try:
                    p_enc = self._encode_p_single(prov_info["effective"], prov_info.get("text"))
                except Exception as exc:
                    p_error = f"Failed to run P encoder: {exc}"
                    warnings.append(p_error)
                    p_enc = {"available": False, "score": None, "text": ""}
            else:
                p_enc = {"available": False, "score": None, "text": ""}

            # 5. Evaluate requested models
            report_progress("Đang chạy các mô hình đã chọn...")
            predictions: dict[str, dict[str, Any]] = {}

            def make_entry(model_id: str, score: float, threshold: float, extra: dict | None = None) -> dict[str, Any]:
                selected_threshold = (
                    threshold if threshold_override is None else threshold_override
                )
                verdict = "AI-GENERATED" if score >= selected_threshold else "REAL"
                payload = {
                    "model_id": model_id,
                    "status": "ok",
                    "score": float(score),
                    "threshold": float(selected_threshold),
                    "verdict": verdict,
                    "confidence": float(
                        abs(score - selected_threshold)
                        / max(selected_threshold, 1.0 - selected_threshold)
                    ),
                }
                if extra:
                    payload.update(extra)
                return payload

            if "f" in selected:
                report_progress("Đang tính kết quả mô hình Forensic (F)...")
                if f_info.get("available"):
                    predictions["f"] = make_entry("f", f_info["prob"], 0.5, {"logit": f_info["logit"]})
                else:
                    predictions["f"] = {"model_id": "f", "status": "unavailable", "reason": f_info.get("reason")}

            if "s" in selected:
                report_progress("Đang tính kết quả mô hình Semantic (S)...")
                if s_enc.get("available"):
                    predictions["s"] = make_entry("s", s_enc["score"], 0.5)
                else:
                    predictions["s"] = {
                        "model_id": "s",
                        "status": "unavailable",
                        "reason": s_error or "No semantic report available.",
                    }

            if "p" in selected:
                report_progress("Đang tính kết quả mô hình Provenance (P)...")
                if pb and p_error is None:
                    predictions["p"] = make_entry(
                        "p",
                        p_enc["score"],
                        0.5,
                        {"provenance_available": bool(p_enc["available"])},
                    )
                else:
                    predictions["p"] = {
                        "model_id": "p",
                        "status": "unavailable",
                        "reason": p_error or "Missing weight/p.pt",
                    }

            # Shared tensor pack for SFP and RC
            can_run_f_fusion = f_info.get("available") or allow_zero_f_fallback
            if any(m in selected for m in ("sfp", "rc")):
                if s_error is not None or p_error is not None or "pooled" not in s_enc or "pooled" not in p_enc:
                    reason = s_error or p_error or "Required S/P branch encoder unavailable."
                    for mid in ("sfp", "rc"):
                        if mid in selected:
                            predictions[mid] = {"model_id": mid, "status": "unavailable", "reason": reason}
                elif not can_run_f_fallback_ok(f_info, allow_zero_f_fallback):
                    reason = f_info.get("reason") or "Forensic SPAI features unavailable."
                    for mid in ("sfp", "rc"):
                        if mid in selected:
                            predictions[mid] = {"model_id": mid, "status": "unavailable", "reason": reason}
                else:
                    if not f_info.get("available") and allow_zero_f_fallback:
                        f_tensor = torch.zeros(1, F_DIM, dtype=torch.float32, device=self.device)
                        f_fallback_note = True
                        warnings.append("Zero-F fallback enabled: F vector replaced with zeros (experimental accuracy degraded).")
                    else:
                        f_tensor = torch.from_numpy(f_info["f_vec"][None]).to(self.device)
                        f_fallback_note = False

                    features = {
                        "s": s_enc["pooled"],
                        "f": f_tensor,
                        "p": p_enc["pooled"],
                        "s_tokens": s_enc["tokens"],
                        "s_token_mask": s_enc["token_mask"],
                        "p_tokens": p_enc["tokens"],
                        "p_token_mask": p_enc["token_mask"],
                    }
                    available = {
                        "s": torch.tensor([1.0 if s_enc["available"] else 0.0], dtype=torch.float32, device=self.device),
                        "f": torch.ones(1, dtype=torch.float32, device=self.device),
                        "p": torch.tensor([1.0 if p_enc["available"] else 0.0], dtype=torch.float32, device=self.device),
                    }

                    if "sfp" in selected:
                        try:
                            report_progress("Đang chạy mô hình kết hợp SFP...")
                            sfp_model = self._ensure_sfp(s_enc["pooled"].shape[1], p_enc["pooled"].shape[1])
                            with torch.inference_mode():
                                sfp_prob = float(sfp_model(features, available).sigmoid()[0].item())
                            predictions["sfp"] = make_entry("sfp", sfp_prob, 0.5, {"zero_f_fallback": f_fallback_note})
                        except Exception as exc:
                            predictions["sfp"] = {"model_id": "sfp", "status": "error", "reason": str(exc)}

                    if "rc" in selected:
                        try:
                            report_progress("Đang chạy mô hình Residual Correction (RC)...")
                            rc_bundle = self._ensure_rc(s_enc["pooled"].shape[1], p_enc["pooled"].shape[1])
                            rc_model = rc_bundle["model"]
                            thresholds = rc_bundle["thresholds"]
                            thresh = float(thresholds.get(threshold_mode, thresholds.get("raw", 0.5)))
                            if threshold_mode == "0.5":
                                thresh = 0.5
                            with torch.inference_mode():
                                logits, base_logits, content_mass = rc_model.forward_details(
                                    features,
                                    available,
                                    enable_delta_s=enable_delta_s,
                                    enable_delta_p=enable_delta_p,
                                )
                                rc_prob = float(logits.sigmoid()[0].item())
                                base_prob = float(base_logits.sigmoid()[0].item())
                                mass_np = content_mass[0].cpu().numpy()  # (2, 4): [s, p] x 4 heads
                            predictions["rc"] = make_entry(
                                "rc",
                                rc_prob,
                                thresh,
                                {
                                    "base_sfp_score": base_prob,
                                    "correction_delta": rc_prob - base_prob,
                                    "delta_s_enabled": enable_delta_s,
                                    "delta_p_enabled": enable_delta_p,
                                    "thresholds": {
                                        "raw": float(thresholds.get("raw", 0.5)),
                                        "controlled": float(thresholds.get("controlled", 0.5)),
                                        "fixed_0_5": 0.5,
                                    },
                                    "gates": {
                                        "s_heads_content_mass": [round(float(x), 4) for x in mass_np[0]],
                                        "s_heads_null_gate": [round(float(1.0 - x), 4) for x in mass_np[0]],
                                        "p_heads_content_mass": [round(float(x), 4) for x in mass_np[1]],
                                        "p_heads_null_gate": [round(float(1.0 - x), 4) for x in mass_np[1]],
                                    },
                                    "zero_f_fallback": f_fallback_note,
                                },
                            )
                        except Exception as exc:
                            predictions["rc"] = {"model_id": "rc", "status": "error", "reason": str(exc)}

            f_text_str = f_info.get("forensic_text") if f_info.get("available") else None
            if "rcca" in selected:
                try:
                    report_progress("Đang chạy mô hình RCCA...")
                    res = self._run_rcca(semantic_report, f_text_str, prov_info["effective"])
                    if res["status"] == "ok":
                        th = 0.5 if threshold_mode == "0.5" else res["threshold_validation"]
                        predictions["rcca"] = make_entry(
                            "rcca",
                            res["score"],
                            th,
                            {
                                "thresholds": {"validation": res["threshold_validation"], "fixed_0_5": 0.5},
                                "active_coalitions": res["active_coalitions"],
                            },
                        )
                    else:
                        predictions["rcca"] = {"model_id": "rcca", "status": "unavailable", "reason": res["reason"]}
                except Exception as exc:
                    predictions["rcca"] = {"model_id": "rcca", "status": "error", "reason": str(exc)}

            if "scca" in selected:
                try:
                    report_progress("Đang chạy mô hình SCCA...")
                    res = self._run_scca(semantic_report, f_text_str, prov_info["effective"])
                    if res["status"] == "ok":
                        th = 0.5 if threshold_mode == "0.5" else res["threshold_validation"]
                        predictions["scca"] = make_entry(
                            "scca",
                            res["score"],
                            th,
                            {
                                "thresholds": {"validation": res["threshold_validation"], "fixed_0_5": 0.5},
                                "active_coalitions": res["active_coalitions"],
                            },
                        )
                    else:
                        predictions["scca"] = {"model_id": "scca", "status": "unavailable", "reason": res["reason"]}
                except Exception as exc:
                    predictions["scca"] = {"model_id": "scca", "status": "error", "reason": str(exc)}

            report_progress("Đang hoàn tất và chuẩn bị kết quả...")
            return {
                "image": {
                    "filename": image_path.name,
                    "sha256": sha256_hex,
                    "benchmark_match": {
                        "split": cached["split"],
                        "image_name": cached["image_name"],
                        "source": cached.get("source"),
                        "generator": cached.get("generator"),
                        "ground_truth_label": cached.get("label"),
                    }
                    if cached
                    else None,
                },
                "evidence": {
                    "semantic": {
                        "available": bool(semantic_report),
                        "source": semantic_meta["source"],
                        "model_id": semantic_meta["model_id"],
                        "report": semantic_report,
                        "s_score": s_enc.get("score"),
                    },
                    "forensic": {
                        "available": bool(f_info.get("available")),
                        "source": f_info.get("cache_source"),
                        "logit": f_info.get("logit"),
                        "prob": f_info.get("prob"),
                        "srs": f_info.get("srs_named"),
                        "text": f_info.get("forensic_text"),
                        "reason": f_info.get("reason"),
                    },
                    "provenance": {
                        "available": bool(p_enc.get("available")),
                        "extraction_backend": prov_info.get("extraction_backend"),
                        "p_score": p_enc.get("score"),
                        "text": p_enc.get("text") or prov_info.get("text") or "[PROVENANCE]\nEvidence unavailable.",
                        "exif": prov_info["natural"].get("exif"),
                        "xmp": prov_info["natural"].get("xmp"),
                        "dng": prov_info["natural"].get("dng"),
                        "c2pa": {
                            k: v
                            for k, v in (prov_info["natural"].get("c2pa") or {}).items()
                            if k != "manifest"
                        },
                        "units": prov_info.get("units", []),
                    },
                },
                "predictions": predictions,
                "warnings": warnings,
            }


def can_run_f_fallback_ok(f_info: dict[str, Any], allow_zero_f_fallback: bool) -> bool:
    return bool(f_info.get("available")) or allow_zero_f_fallback
