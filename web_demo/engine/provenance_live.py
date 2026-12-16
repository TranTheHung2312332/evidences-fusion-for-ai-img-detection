"""Live provenance (EXIF / XMP / DNG / C2PA) extraction for uploaded images."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from src.provenance import effective_to_text, natural_to_effective, selected_provenance

EXCLUDED_TAG_GROUPS = {"sourcefile", "file", "system", "exiftool"}


def _norm_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _leaf_key(key: str) -> str:
    return str(key).rsplit(":", 1)[-1]


def _valid_scalar(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and (math.isnan(value) or not math.isfinite(value)):
        return False
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null", "nan", "-"}:
        return False
    return True


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", errors="replace").strip("\x00").strip()
            return text[:512] if text else f"(Binary {len(value)} bytes)"
        except Exception:
            return f"(Binary {len(value)} bytes)"
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    # PIL IFDRational or Fraction
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            return float(value)
        except Exception:
            return str(value)
    return str(value)


def _find_tag(tags: dict, aliases: list[str]) -> Any:
    by_leaf: dict[str, list[Any]] = defaultdict(list)
    for key, value in tags.items():
        by_leaf[_norm_token(_leaf_key(key))].append(value)
    for alias in aliases:
        for value in by_leaf.get(_norm_token(alias), []):
            if _valid_scalar(value):
                return value
    return None


def _to_float(value: Any) -> float | None:
    if not _valid_scalar(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        res = float(value)
        return res if math.isfinite(res) else None
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            res = float(value)
            return res if math.isfinite(res) else None
        except Exception:
            return None
    text = str(value).strip()
    try:
        if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", text):
            res = float(Fraction(text.replace(" ", "")))
            return res if math.isfinite(res) else None
        res = float(text)
        return res if math.isfinite(res) else None
    except Exception:
        match = re.search(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text)
        if match:
            try:
                res = float(match.group(0))
                return res if math.isfinite(res) else None
            except Exception:
                pass
    return None


def _exif_group(key: str) -> str:
    return str(key).split(":", 1)[0]


def _normalize_exif(tags: dict) -> dict:
    make = _find_tag(tags, ["Make"])
    model = _find_tag(tags, ["Model", "CameraModelName"])
    lens = _find_tag(tags, ["LensModel", "LensID", "LensType"])
    iso = _to_float(_find_tag(tags, ["ISO", "PhotographicSensitivity", "ISOSetting", "ISOSpeedRatings"]))
    f_number = _to_float(_find_tag(tags, ["FNumber", "Aperture"]))
    exposure = _to_float(_find_tag(tags, ["ExposureTime"]))
    focal = _to_float(_find_tag(tags, ["FocalLength"]))
    software = _find_tag(tags, ["Software"])
    dt = _find_tag(tags, ["DateTimeOriginal"])
    gps_leaves = {
        "gpslatitude",
        "gpslongitude",
        "gpsposition",
        "gpslatituderef",
        "gpslongituderef",
        "gpsaltitude",
        "gpsdestlatitude",
        "gpsdestlongitude",
    }
    gps_present = any(_norm_token(_leaf_key(k)) in gps_leaves and _valid_scalar(v) for k, v in tags.items())
    canonical = any(
        [
            make is not None,
            model is not None,
            lens is not None,
            iso is not None,
            f_number is not None,
            exposure is not None,
            focal is not None,
            software is not None,
            dt is not None,
            gps_present,
        ]
    )
    explicit_exif = any(_exif_group(k).lower() in {"exif", "exififd", "gps", "interopifd"} for k in tags)
    present = bool(canonical or explicit_exif)
    return {
        "present": present,
        "make_present": make is not None,
        "model_present": model is not None,
        "lens_model_present": lens is not None,
        "iso": iso,
        "f_number": f_number,
        "exposure_time_s": exposure,
        "focal_length_mm": focal,
        "software_present": software is not None,
        "software_raw": None if software is None else str(software),
        "datetime_original_present": dt is not None,
        "gps_present": bool(gps_present),
        "make_raw": None if make is None else str(make),
        "model_raw": None if model is None else str(model),
        "lens_model_raw": None if lens is None else str(lens),
        "natural_origin": "embedded" if present else "none",
    }


def _normalize_xmp(tags: dict) -> dict:
    xmp_keys = [k for k in tags if _exif_group(k).lower().startswith("xmp")]
    creator = _find_tag(tags, ["CreatorTool"])
    return {
        "present": bool(xmp_keys or creator is not None),
        "creator_tool_present": creator is not None,
        "creator_tool_raw": None if creator is None else str(creator),
    }


def _any_tag_present(tags: dict, aliases: list[str]) -> bool:
    tokens = {_norm_token(a) for a in aliases}
    return any(_norm_token(_leaf_key(k)) in tokens and _valid_scalar(v) for k, v in tags.items())


def _normalize_dng(tags: dict, path: Path) -> dict:
    dng_version = _find_tag(tags, ["DNGVersion"])
    present = path.suffix.lower() == ".dng" or dng_version is not None
    out = {
        "present": bool(present),
        "color_matrix_present": _any_tag_present(tags, ["ColorMatrix1", "ColorMatrix2", "ColorMatrix3"]),
        "camera_calibration_present": _any_tag_present(
            tags, ["CameraCalibration1", "CameraCalibration2", "CameraCalibration3"]
        ),
        "measured_rggb_present": _any_tag_present(tags, ["WB_RGGBLevelsMeasured", "MeasuredRGGB", "MeasuredRGGBLevels"]),
        "black_level_present": _any_tag_present(tags, ["BlackLevel", "BlackLevelRepeatDim"]),
        "white_level_present": _any_tag_present(tags, ["WhiteLevel"]),
        "cfa_present": _any_tag_present(tags, ["CFAPattern", "CFAPlaneColor", "CFARepeatPatternDim"]),
        "dng_version_present": dng_version is not None,
    }
    if dng_version is not None:
        out["dng_version"] = dng_version
    return out


def _exiftool_c2pa_signal(tags: dict) -> bool:
    needles = ("c2pa", "jumbf", "contentcredential")
    for key, value in tags.items():
        if _leaf_key(key).lower() in {"sourcefile", "filename", "directory"}:
            continue
        if any(n in _norm_token(key) for n in needles):
            return True
        if isinstance(value, str) and any(n in _norm_token(value[:4096]) for n in needles):
            return True
    return False


def _parse_xmp_xml(xml_text: str, tags: dict[str, Any]) -> None:
    if not xml_text or len(xml_text) > 2_000_000:
        return
    try:
        start = xml_text.find("<x:xmpmeta")
        if start < 0:
            start = xml_text.find("<rdf:RDF")
        if start >= 0:
            xml_text = xml_text[start:]
        end = xml_text.rfind(">")
        if end > 0:
            xml_text = xml_text[: end + 1]
        root = ET.fromstring(xml_text)
    except Exception:
        return

    for elem in root.iter():
        tag_name = elem.tag.rsplit("}", 1)[-1]
        if elem.text and elem.text.strip():
            tags.setdefault(f"XMP:{tag_name}", elem.text.strip())
        for attr_key, attr_val in elem.attrib.items():
            attr_name = attr_key.rsplit("}", 1)[-1]
            if attr_val and attr_val.strip():
                tags.setdefault(f"XMP:{attr_name}", attr_val.strip())


def _extract_tags_with_exiftool(path: Path) -> dict[str, Any] | None:
    exe = shutil.which("exiftool")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "-json", "-G1", "-n", "-api", "LargeFileSupport=1", str(path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        items = json.loads(proc.stdout)
        if items and isinstance(items[0], dict):
            return items[0]
    except Exception:
        return None
    return None


def _extract_tags_with_pillow(path: Path) -> dict[str, Any]:
    tags: dict[str, Any] = {}
    if path.suffix.lower() == ".dng":
        return tags
    try:
        with Image.open(path) as img:
            # 1. PNG / WebP / JPEG info metadata
            for k, v in (img.info or {}).items():
                if k == "XML:com.adobe.xmp" and isinstance(v, (str, bytes)):
                    xml_str = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                    _parse_xmp_xml(xml_str, tags)
                elif k in ("exif", "icc_profile", "photoshop"):
                    continue
                elif isinstance(v, (str, int, float)):
                    tags[f"ImageInfo:{k}"] = v

            # 2. Check JPEG APP1 XMP packet if available via applist
            for marker, data in getattr(img, "applist", []):
                if marker == "APP1" and data.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                    _parse_xmp_xml(data[29:].decode("utf-8", errors="ignore"), tags)

            # 3. Standard EXIF + sub-IFDs
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
                    tags[f"IFD0:{name}"] = _json_safe(val)
                for ifd_name, ifd_id in (("ExifIFD", 0x8769), ("GPS", 0x8825), ("InteropIFD", 0xA005)):
                    try:
                        sub = exif.get_ifd(ifd_id)
                        lookup = ExifTags.GPSTAGS if ifd_name == "GPS" else ExifTags.TAGS
                        for tag_id, val in sub.items():
                            name = lookup.get(tag_id, f"Tag_{tag_id}")
                            tags[f"{ifd_name}:{name}"] = _json_safe(val)
                    except Exception:
                        continue
    except Exception:
        pass
    return tags


def _scan_raw_c2pa_signal(raw_bytes: bytes) -> dict[str, Any]:
    """Best-effort pure-Python JUMBF/C2PA inspection when c2pa-python is unavailable."""
    has_jumbf = (b"jumb" in raw_bytes and b"c2pa" in raw_bytes) or b"caBX" in raw_bytes
    if not has_jumbf:
        return {"present": False, "manifest": None, "parser_status": "no_manifest_or_unsupported"}

    # Try matching common C2PA assertion markers cleanly without fabricating claims
    text_view = raw_bytes.decode("latin-1", errors="ignore")
    actions = []
    for action_name in ("c2pa.created", "c2pa.opened", "c2pa.edited", "c2pa.published"):
        if action_name in text_view:
            actions.append({"action": action_name})
    source_type = None
    if "trainedAlgorithmicMedia" in text_view:
        source_type = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
    elif "digitalCapture" in text_view:
        source_type = "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"

    if actions and source_type:
        actions[0]["digitalSourceType"] = source_type
        manifest_stub = {
            "active_manifest": "embedded_c2pa",
            "manifests": {
                "embedded_c2pa": {
                    "assertions": [{"label": "c2pa.actions", "data": {"actions": actions}}],
                    "ingredients": [],
                }
            },
        }
        return {
            "present": True,
            "manifest": manifest_stub,
            "parser_status": "manifest_present_fallback_scan",
        }
    return {"present": True, "manifest": None, "parser_status": "unparsed_with_signal"}


def _read_c2pa(path: Path, raw_bytes: bytes, tags: dict[str, Any]) -> dict[str, Any]:
    hint = _exiftool_c2pa_signal(tags)
    try:
        import c2pa  # type: ignore

        context = c2pa.Context.from_dict({"verify": {"remote_manifest_fetch": False, "ocsp_fetch": False}})
        try:
            with c2pa.Reader(str(path), context=context) as reader:
                payload = json.loads(reader.json())
                embedded = bool(reader.is_embedded())
                remote_url = reader.get_remote_url()
                present = bool(payload.get("active_manifest") or payload.get("manifests") or embedded or remote_url)
                return {
                    "present": present,
                    "manifest": payload,
                    "embedded": embedded,
                    "remote_manifest_url": remote_url,
                    "parser_status": "manifest_present" if present else "no_manifest",
                }
        finally:
            context.close()
    except ImportError:
        scanned = _scan_raw_c2pa_signal(raw_bytes)
        if scanned["present"]:
            return scanned
        if hint:
            return {"present": True, "manifest": None, "parser_status": "unparsed_with_signal"}
        return {"present": False, "manifest": None, "parser_status": "no_manifest_or_unsupported"}
    except Exception as exc:
        return {
            "present": bool(hint),
            "manifest": None,
            "parser_status": "unparsed_with_signal" if hint else "no_manifest_or_unsupported",
            "error_type": type(exc).__name__,
        }


def extract_live_provenance(path: Path, raw_bytes: bytes, p_tokenizer=None, token_budget: int = 512) -> dict[str, Any]:
    """Extract normalized provenance (`natural`, `effective`, `[PROVENANCE]` text, and summary)."""
    exiftool_tags = _extract_tags_with_exiftool(path)
    extraction_backend = "exiftool" if exiftool_tags is not None else "pillow"
    raw_tags = exiftool_tags if exiftool_tags is not None else _extract_tags_with_pillow(path)

    filtered_tags = {
        k: _json_safe(v)
        for k, v in raw_tags.items()
        if str(k).split(":", 1)[0].lower() not in EXCLUDED_TAG_GROUPS
    }

    natural = {
        "exif": _normalize_exif(raw_tags),
        "xmp": _normalize_xmp(raw_tags),
        "dng": _normalize_dng(raw_tags, path),
        "c2pa": _read_c2pa(path, raw_bytes, raw_tags),
        "tags": filtered_tags,
    }
    effective = natural_to_effective(natural)
    text = effective_to_text(effective, p_tokenizer, token_budget) if p_tokenizer is not None else None
    units = selected_provenance(effective["evidence"]) if effective.get("available") else []

    return {
        "extraction_backend": extraction_backend,
        "natural": natural,
        "effective": effective,
        "available": bool(text is not None) if p_tokenizer is not None else bool(effective.get("available")),
        "text": text,
        "units": [{"label": k, "value": v} for k, v in units],
    }
