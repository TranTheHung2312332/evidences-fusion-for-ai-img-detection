from __future__ import annotations

import base64
import io
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

SEMANTIC_PROMPT = """
You are the semantic-evidence branch. Inspect only visible pixels;
ignore filename, metadata, and source claims.

Inspect each category in turn: anatomy; object structure; text and symbols; geometry
and spatial relationships; lighting, shadows, and reflections; texture; boundaries;
and possible local editing. Report both clearly visible inconsistencies and
localized irregularities worth reviewing when grounded in visible structure. They do not need
to prove AI generation. Never output a class, label, boolean, score, confidence,
probability, severity, or verdict.

Do not invent or feel required to find a defect. Blur, shallow depth of field,
compression, occlusion, unreadable small text, overlapping hair, and missing fine
detail are not suspicious by themselves. If they fully explain an apparent issue,
put it only under OBSERVATION LIMITATIONS. Treat marks as malformed text only when
they are clearly linguistic and sharp enough to inspect; diagrams, handwriting,
patterns, faint marks, and overexposed content are not text anomalies.

Report all independently grounded observations that could help a human reviewer.
Do not stop after finding the first issue and do not impose a fixed observation count.
For each candidate, write two to four sentences covering its category, precise region,
concrete visible structure, why it merits review, and
"Possible ordinary explanation: ..." Use cautious, specific wording. Do not repeat
the same visual issue in different categories. If no grounded candidate remains,
use the no-observation sentence below.

Return plain English text exactly in this format:

SCENE SUMMARY
<Describe the main subjects, setting, actions, and visible layout in two to four sentences.>

SUSPICIOUS OBSERVATIONS
- <[category] region — observation. Possible ordinary explanation: ...>
or
- No specific suspicious detail is supported at the visible level of detail.

OBSERVATION LIMITATIONS
- <Relevant limitation.>
or
- No significant viewing limitation.

Do not return JSON, HTML, tables, code fences, or an authenticity conclusion.
Example output:
SCENE SUMMARY
A person is standing beside a wooden table in a living room. Several household objects are arranged on the table, with indoor lighting illuminating the scene.
SUSPICIOUS OBSERVATIONS
- [Object structure] The handle of the cup near the center of the table appears to merge into the cup body without a clearly distinguishable attachment boundary. This localized structure merits review because the handle and cup body do not appear to have a coherent visible connection. Possible ordinary explanation: The viewing angle, partial occlusion, or image resolution may obscure the handle's actual attachment.
OBSERVATION LIMITATIONS
- Some small objects in the background are too distant to inspect reliably.
"""

DEFAULT_VLM_MODEL = "gemma-4-26b-a4b-it"
MAX_SIDE = 2048
MAX_OUTPUT_TOKENS = 8192
GEMINI_CONNECT_TIMEOUT_SECONDS = 15
DEFAULT_GEMINI_READ_TIMEOUT_SECONDS = 240
GEMINI_MAX_RETRIES = 6
GEMINI_RETRY_BASE_DELAY_SECONDS = 1
GEMINI_RETRY_MAX_DELAY_SECONDS = 30
SEMANTIC_HEADINGS = (
    "SCENE SUMMARY",
    "SUSPICIOUS OBSERVATIONS",
    "OBSERVATION LIMITATIONS",
)

PUBLIC_URL="https://fails-frontier-rom-delayed.trycloudflare.com"


class _SemanticResponseError(ValueError):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def prepare_clean_png(path: Path, max_side: int = MAX_SIDE) -> bytes:
    """Decode RGB image without metadata as PNG bytes (matches build_sematic_reports.ipynb)."""
    original = path.read_bytes()
    if path.suffix.lower() == ".dng":
        import rawpy

        with rawpy.imread(io.BytesIO(original)) as raw:
            image = Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8))
    else:
        with Image.open(io.BytesIO(original)) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    clean = Image.new("RGB", image.size)
    clean.paste(image)
    buf = io.BytesIO()
    clean.save(buf, format="PNG")
    data = buf.getvalue()
    if len(data) > 13_500_000:
        # Shrink slightly if PNG exceeds Google AI Studio inline payload limit
        clean.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        clean.save(buf, format="PNG")
        data = buf.getvalue()
    return data


def _extract_report_text(body: dict[str, Any]) -> tuple[str, str | None]:
    candidates = body.get("candidates") or []
    if not candidates:
        block_reason = (body.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise _SemanticResponseError(
                f"Gemini returned no candidates; prompt block reason: {block_reason}.",
                retryable=False,
            )
        raise _SemanticResponseError(
            "Gemini returned no candidates or semantic text.",
            retryable=True,
        )

    candidate = candidates[0]
    finish = candidate.get("finishReason")
    if finish == "MAX_TOKENS":
        raise _SemanticResponseError(
            "Gemini semantic report was truncated (finishReason=MAX_TOKENS).",
            retryable=True,
        )
    if finish and finish != "STOP":
        raise _SemanticResponseError(
            f"VLM stopped with finishReason={finish}",
            retryable=False,
        )
    parts = candidate.get("content", {}).get("parts", [])
    value = "".join(p.get("text", "") for p in parts if not p.get("thought", False)).strip()
    if not value:
        details = [f"finishReason={finish or 'unknown'}", f"parts={len(parts)}"]
        thought_parts = sum(1 for part in parts if part.get("thought") and part.get("text"))
        if thought_parts:
            details.append(f"thoughtParts={thought_parts}")
        raise _SemanticResponseError(
            f"Gemini returned no final semantic text ({', '.join(details)}).",
            retryable=True,
        )
    if len(value) > 20_000:
        raise _SemanticResponseError(
            f"Gemini semantic report is too long ({len(value)} characters; maximum is 20000).",
            retryable=True,
        )

    lines = [
        line
        for line in value.splitlines()
        if not re.fullmatch(r"\s*```.*\s*", line)
    ]
    sections: list[tuple[int, str, str]] = []
    for index, line in enumerate(lines):
        normalized = re.sub(r"[*_]", "", line).strip()
        normalized = re.sub(r"^#{1,6}\s*", "", normalized).strip()
        for heading in SEMANTIC_HEADINGS:
            if normalized.casefold() == heading.casefold() or normalized.casefold() == f"{heading}:".casefold():
                sections.append((index, heading, ""))
                break
            prefix = f"{heading}:"
            if normalized.casefold().startswith(prefix.casefold()):
                sections.append((index, heading, normalized[len(prefix):].strip()))
                break

    found = [heading for _, heading, _ in sections]
    missing = [heading for heading in SEMANTIC_HEADINGS if heading not in found]
    if missing:
        raise _SemanticResponseError(
            f"Gemini report is missing required section(s): {', '.join(missing)}.",
            retryable=True,
        )
    duplicates = [heading for heading in SEMANTIC_HEADINGS if found.count(heading) > 1]
    if duplicates:
        raise _SemanticResponseError(
            f"Gemini report repeats section(s): {', '.join(duplicates)}.",
            retryable=True,
        )
    if found != list(SEMANTIC_HEADINGS):
        raise _SemanticResponseError(
            "Gemini report sections are not in the required order.",
            retryable=True,
        )

    normalized_sections: list[str] = []
    for position, (start, heading, inline_text) in enumerate(sections):
        end = sections[position + 1][0] if position + 1 < len(sections) else len(lines)
        content = "\n".join(
            ([inline_text] if inline_text else []) + lines[start + 1:end]
        ).strip()
        if not content:
            raise _SemanticResponseError(
                f"Gemini report section '{heading}' is empty.",
                retryable=True,
            )
        normalized_sections.append(f"{heading}\n{content}")

    return "\n\n".join(normalized_sections), body.get("modelVersion")


def generate_semantic_report(
    image_path: Path,
    api_key: str | None = None,
    model_id: str = DEFAULT_VLM_MODEL,
) -> dict[str, Any]:
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "No Gemini/Google AI Studio API key provided. Enter an API key in the UI, set GEMINI_API_KEY, paste a manual report, or choose Skip Semantic."
        )
    png_bytes = prepare_clean_png(image_path)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": SEMANTIC_PROMPT},
                    {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png_bytes).decode("ascii")}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": MAX_OUTPUT_TOKENS},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    # url = PUBLIC_URL
    try:
        read_timeout = int(
            os.environ.get(
                "GEMINI_READ_TIMEOUT_SECONDS",
                str(DEFAULT_GEMINI_READ_TIMEOUT_SECONDS),
            )
        )
    except ValueError as exc:
        raise ValueError("GEMINI_READ_TIMEOUT_SECONDS must be a positive integer.") from exc
    if read_timeout <= 0:
        raise ValueError("GEMINI_READ_TIMEOUT_SECONDS must be a positive integer.")

    last_error: Exception | None = None
    for attempt in range(GEMINI_MAX_RETRIES + 1):
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                timeout=(GEMINI_CONNECT_TIMEOUT_SECONDS, read_timeout),
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_error = exc
        else:
            if resp.status_code != 200:
                detail = resp.text[:600]
                message = f"Google AI Studio API error (HTTP {resp.status_code}): {detail}"
                if resp.status_code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(message)
                last_error = RuntimeError(message)
            else:
                try:
                    body = resp.json()
                except ValueError as exc:
                    last_error = RuntimeError(
                        f"Google AI Studio returned invalid JSON: {exc}"
                    )
                else:
                    try:
                        report, model_version = _extract_report_text(body)
                    except _SemanticResponseError as exc:
                        if not exc.retryable:
                            raise
                        last_error = exc
                    else:
                        return {
                            "report": report,
                            "model_id": model_version or model_id,
                            "source": "live_vlm",
                        }

        if attempt == GEMINI_MAX_RETRIES:
            break
        delay = min(
            GEMINI_RETRY_BASE_DELAY_SECONDS * 2,
            GEMINI_RETRY_MAX_DELAY_SECONDS,
        )
        logging.getLogger(__name__).warning(
            "Gemini semantic request failed (attempt %d/%d): %s; retrying in %d seconds.",
            attempt + 1,
            GEMINI_MAX_RETRIES + 1,
            last_error,
            delay,
        )
        time.sleep(delay)

    raise RuntimeError(
        f"Gemini semantic request failed after {GEMINI_MAX_RETRIES + 1} attempts "
        f"({GEMINI_MAX_RETRIES} retries): {last_error}"
    ) from last_error
