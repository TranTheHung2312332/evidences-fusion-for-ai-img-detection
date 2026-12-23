from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import tempfile
import traceback
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
STATIC_DIR = DEMO_DIR / "static"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from web_demo.engine.predictor import DemoInferencePipeline
from web_demo.engine.semantic_live import DEFAULT_VLM_MODEL, translate_semantic_report

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

_PROGRESS_LOCK = threading.Lock()
_PROGRESS_STATES: dict[str, dict] = {}
_PROGRESS_TTL_SECONDS = 1800


def _prune_progress_states(now: float) -> None:
    expired = [
        progress_id
        for progress_id, state in _PROGRESS_STATES.items()
        if now - state["updated_at"] > _PROGRESS_TTL_SECONDS
    ]
    for progress_id in expired:
        del _PROGRESS_STATES[progress_id]


def _start_progress(progress_id: str, stage: str) -> None:
    now = time.monotonic()
    with _PROGRESS_LOCK:
        _prune_progress_states(now)
        _PROGRESS_STATES[progress_id] = {
            "status": "running",
            "steps": [{"label": stage, "status": "active"}],
            "updated_at": now,
        }


def _advance_progress(progress_id: str, stage: str) -> None:
    now = time.monotonic()
    with _PROGRESS_LOCK:
        state = _PROGRESS_STATES.get(progress_id)
        if state is None or state["status"] != "running":
            return
        if state["steps"]:
            state["steps"][-1]["status"] = "done"
        state["steps"].append({"label": stage, "status": "active"})
        state["updated_at"] = now


def _update_semantic_progress(progress_id: str, phase: str, text: str) -> None:
    with _PROGRESS_LOCK:
        state = _PROGRESS_STATES.get(progress_id)
        if state is None or state["status"] != "running":
            return
        if phase == "reset":
            state.pop("semantic_stream", None)
        else:
            stream = state.get("semantic_stream")
            if stream is None or stream["phase"] != phase:
                state["semantic_stream"] = {"phase": phase, "text": text}
            else:
                stream["text"] += text
        state["updated_at"] = time.monotonic()


def _finish_progress(progress_id: str, status: str) -> None:
    now = time.monotonic()
    with _PROGRESS_LOCK:
        state = _PROGRESS_STATES.get(progress_id)
        if state is None:
            return
        if state["steps"] and state["steps"][-1]["status"] == "active":
            state["steps"][-1]["status"] = "done" if status == "complete" else "failed"
        state["status"] = status
        state["updated_at"] = now


def _get_progress(progress_id: str) -> dict | None:
    now = time.monotonic()
    with _PROGRESS_LOCK:
        _prune_progress_states(now)
        state = _PROGRESS_STATES.get(progress_id)
        if state is None:
            return None
        return {
            "status": state["status"],
            "steps": [dict(step) for step in state["steps"]],
            "semantic_stream": dict(state["semantic_stream"]) if "semantic_stream" in state else None,
        }


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], tuple[str, bytes] | None]:
    """Parse multipart/form-data safely using stdlib email.parser (no deprecated cgi)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_policy).parsebytes(header + body)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data payload.")

    fields: dict[str, str] = {}
    uploaded_file: tuple[str, bytes] | None = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None:
            safe_name = Path(filename).name
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name) or "upload.jpg"
            uploaded_file = (safe_name, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, uploaded_file


def make_handler(pipeline: DemoInferencePipeline):
    class DemoRequestHandler(BaseHTTPRequestHandler):
        server_version = "DetectAIImageDemo/1.0"

        def log_message(self, format: str, *args) -> None:
            if self.path.startswith("/api/progress/"):
                return
            sys.stdout.write(f"[web_demo] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

        def _send_json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _serve_static(self, rel_path: str) -> None:
            clean = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
            target = (STATIC_DIR / clean).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
                return
            data = target.read_bytes()
            ctype = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
            elif path == "/api/capabilities":
                try:
                    self._send_json(HTTPStatus.OK, pipeline.capabilities())
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            elif path.startswith("/api/progress/"):
                progress_id = path[len("/api/progress/"):]
                if not re.fullmatch(r"[0-9a-f]{32}", progress_id):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid progress ID."})
                    return
                progress = _get_progress(progress_id)
                if progress is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Progress not found."})
                else:
                    self._send_json(HTTPStatus.OK, progress)
            else:
                self._serve_static(path)

        def _translate_semantic(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 128 * 1024:
                    raise ValueError("Invalid translation request size.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object.")
                model_id = data.get("vlm_model", DEFAULT_VLM_MODEL)
                if not isinstance(model_id, str):
                    raise ValueError("Invalid VLM model.")
                translation = translate_semantic_report(data.get("report"), model_id)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, {"translation": translation})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]

            print(f"[DEBUG] POST path: {path}")
            print(f"[DEBUG] Content-Type: {self.headers.get('Content-Type')}")
            print(f"[DEBUG] Content-Length: {self.headers.get('Content-Length')}")

            if path == "/api/translate":
                self._translate_semantic()
                return
            if path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint."})
                return

            progress_id = self.headers.get("X-Progress-ID", "").strip()
            if not re.fullmatch(r"[0-9a-f]{32}", progress_id):
                progress_id = ""

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
                return
            if length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty request body."})
                return
            if length > MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."},
                )
                return

            content_type = self.headers.get("Content-Type", "")
            body = self.rfile.read(length)
            try:
                fields, uploaded = parse_multipart(content_type, body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Malformed multipart upload: {exc}"})
                return

            if uploaded is None or not uploaded[1]:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing image file (`image` field)."})
                return

            if progress_id:
                _start_progress(progress_id, "Đã nhận ảnh, đang chuẩn bị phân tích...")

            filename, raw_bytes = uploaded
            models_raw = fields.get("models", "rc,rcca,sfp,scca,s,p,f")
            models_to_run = [m.strip() for m in models_raw.split(",") if m.strip()]
            semantic_mode = fields.get("semantic_mode", "auto")
            manual_report = fields.get("manual_report", "")
            api_key = fields.get("api_key", "")
            vlm_model = fields.get("vlm_model", DEFAULT_VLM_MODEL)
            thinking = fields.get("thinking", "false").strip().lower() == "true"
            threshold_mode = fields.get("threshold_mode", "raw")
            threshold_raw = fields.get("threshold_override", "").strip()
            try:
                threshold_override = float(threshold_raw) if threshold_raw else None
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Ngưỡng phân loại phải là một số từ 0 đến 1."},
                )
                return
            if threshold_override is not None and not 0 <= threshold_override <= 1:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Ngưỡng phân loại phải nằm trong khoảng 0 đến 1."},
                )
                return
            use_cache_if_matched = fields.get("use_cache_if_matched", "false").lower() == "true"
            allow_zero_f_fallback = fields.get("allow_zero_f_fallback", "false").lower() == "true"
            enable_delta_s = fields.get("enable_delta_s", "true").lower() == "true"
            enable_delta_p = fields.get("enable_delta_p", "true").lower() == "true"

            try:
                with tempfile.TemporaryDirectory(prefix="detect_ai_demo_") as tmpdir:
                    tmp_path = Path(tmpdir) / filename
                    tmp_path.write_bytes(raw_bytes)
                    result = pipeline.predict(
                        tmp_path,
                        raw_bytes,
                        models_to_run=models_to_run,
                        semantic_mode=semantic_mode,
                        manual_report=manual_report,
                        api_key=api_key,
                        vlm_model=vlm_model,
                        thinking=thinking,
                        threshold_mode=threshold_mode,
                        threshold_override=threshold_override,
                        use_cache_if_matched=use_cache_if_matched,
                        allow_zero_f_fallback=allow_zero_f_fallback,
                        enable_delta_s=enable_delta_s,
                        enable_delta_p=enable_delta_p,
                        progress_callback=(
                            lambda stage: _advance_progress(progress_id, stage)
                            if progress_id
                            else None
                        ),
                        semantic_callback=(
                            (lambda phase, text: _update_semantic_progress(progress_id, phase, text))
                            if progress_id
                            else None
                        ),
                    )
                if progress_id:
                    _finish_progress(progress_id, "complete")
                self._send_json(HTTPStatus.OK, result)
            except Exception as exc:
                if progress_id:
                    _finish_progress(progress_id, "failed")
                traceback.print_exc()
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return DemoRequestHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Detect AI Image standalone web demo.")
    parser.add_argument("--root", type=Path, default=None, help="Project root containing weight/ and datasets/.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = DemoInferencePipeline(root=args.root, demo_dir=DEMO_DIR)
    caps = pipeline.capabilities()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(pipeline))
    print("=" * 64)
    print("Detect AI Image — Standalone Web Demo")
    print(f"URL         : http://{args.host}:{args.port}")
    print(f"Device      : {caps['device']}" + (f" ({caps['gpu_name']})" if caps["gpu_name"] else ""))
    print(f"Weights dir : {caps['weight_dir']}")
    print(f"SPAI (F)    : {'READY' if caps['branches']['f_spai']['ready'] else 'NOT CONFIGURED (run python web_demo/setup_spai.py)'}")
    print(f"API_KEY     : {'SET' if caps['branches']['s_vlm']['env_api_key_present'] else 'Not set (can enter in UI or skip S)'}")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web demo server.")
        server.server_close()


if __name__ == "__main__":
    main()
