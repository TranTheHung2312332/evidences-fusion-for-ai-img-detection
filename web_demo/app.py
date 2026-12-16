from __future__ import annotations

import argparse
import json
import os
import re
import sys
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

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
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
            else:
                self._serve_static(path)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]

            print(f"[DEBUG] POST path: {path}")
            print(f"[DEBUG] Content-Type: {self.headers.get('Content-Type')}")
            print(f"[DEBUG] Content-Length: {self.headers.get('Content-Length')}")

            if path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint."})
                return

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

            filename, raw_bytes = uploaded
            models_raw = fields.get("models", "rc,rcca,sfp,scca,s,p,f")
            models_to_run = [m.strip() for m in models_raw.split(",") if m.strip()]
            semantic_mode = fields.get("semantic_mode", "auto")
            manual_report = fields.get("manual_report", "")
            gemini_api_key = fields.get("gemini_api_key", "")
            vlm_model = fields.get("vlm_model", "gemma-4-26b-a4b-it")
            threshold_mode = fields.get("threshold_mode", "raw")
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
                        gemini_api_key=gemini_api_key,
                        vlm_model=vlm_model,
                        threshold_mode=threshold_mode,
                        use_cache_if_matched=use_cache_if_matched,
                        allow_zero_f_fallback=allow_zero_f_fallback,
                        enable_delta_s=enable_delta_s,
                        enable_delta_p=enable_delta_p,
                    )
                self._send_json(HTTPStatus.OK, result)
            except Exception as exc:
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
    print(f"VLM Env Key : {'SET' if caps['branches']['s_vlm']['env_api_key_present'] else 'Not set (can enter in UI or skip S)'}")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web demo server.")
        server.server_close()


if __name__ == "__main__":
    main()
