from __future__ import annotations

import copy
import json
import random
from collections import Counter

import torch

GENERATORS = (
    "sd35_image",
    "sd3_image",
    "sd21_image",
    "sdxl_image",
    "dalle_image",
    "midjourney_image",
)
IMAGE_COLUMNS = ("coco_image", *GENERATORS)
SCENARIOS = ("P0", "P1", "P2", "P3", "P4")
SCENARIO_RATIOS = (0.6, 0.2, 0.1, 0.06, 0.04)
MASKS = ("minimal", "standard", "leaky")
MASK_RATIOS = (0.7, 0.25, 0.05)


def provenance_json(value) -> str:
    """Serialize provenance structure as compact deterministic JSON."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def natural_to_effective(natural: dict) -> dict:
    """Convert raw extracted metadata record to effective provenance structure."""
    available = any(bool(natural.get(k, {}).get("present")) for k in ("exif", "xmp", "dng", "c2pa"))
    available = available or bool(natural.get("tags"))
    return {"available": available, "evidence": copy.deepcopy(natural)}


def selected_provenance(evidence: dict) -> list[tuple[str, object]]:
    """Extract ordered provenance units from an evidence dictionary."""

    def select_action(action: dict) -> dict:
        result = {key: action[key] for key in ("action", "digitalSourceType") if key in action}
        agent = action.get("softwareAgent")
        if isinstance(agent, dict) and agent.get("name"):
            result["softwareAgent"] = {"name": agent["name"]}
        elif isinstance(agent, str) and agent:
            result["softwareAgent"] = agent
        return result

    exif, xmp = evidence.get("exif", {}), evidence.get("xmp", {})
    c2pa = evidence.get("c2pa", {})
    payload = c2pa.get("manifest") or {}
    units: list[tuple[str, object]] = []

    if c2pa.get("present"):
        status = {k: c2pa[k] for k in ("parser_status",) if c2pa.get(k) is not None}
        if payload.get("validation_state") is not None:
            status["validation_state"] = payload["validation_state"]
        codes = list(
            dict.fromkeys(
                item["code"] for item in payload.get("validation_status", []) if item.get("code")
            )
        )
        if codes:
            status["validation_codes"] = codes
        if not status:
            status["present"] = True
        units.append(("C2PA status", status))

        manifests = payload.get("manifests") or {}
        active = payload.get("active_manifest")
        names = ([active] if active in manifests else []) + [k for k in manifests if k != active]
        indices = {name: i for i, name in enumerate(names)}
        graph, tools = [], []
        for name in names:
            manifest, node = manifests[name], {}
            assertions = []
            for assertion in manifest.get("assertions", []):
                label, data = assertion.get("label", ""), assertion.get("data")
                if not isinstance(data, dict):
                    continue
                if label.startswith("c2pa.actions"):
                    actions = [select_action(action) for action in data.get("actions", [])]
                    entry = {"label": label, "actions": actions}
                    if data.get("templates"):
                        entry["templates"] = [select_action(item) for item in data["templates"]]
                    assertions.append(entry)
                elif label in ("c2pa.ai_generated_content", "c2pa.content-origin", "c2pa.creation-tool"):
                    values = {k: data[k] for k in ("ai_generated", "model", "creator", "tool") if k in data}
                    if values:
                        assertions.append({"label": label, "data": values})
            if assertions:
                node["assertions"] = assertions

            tool_names = [
                item["name"]
                for item in manifest.get("claim_generator_info", [])
                if isinstance(item, dict) and item.get("name")
            ]
            if tool_names:
                tools.append({"manifest_index": indices[name], "names": list(dict.fromkeys(tool_names))})

            ingredients = []
            for ingredient in manifest.get("ingredients", []):
                entry = {k: ingredient[k] for k in ("relationship",) if k in ingredient}
                parent = ingredient.get("active_manifest")
                if parent:
                    entry["manifest_index"] = indices.get(parent)
                    if parent not in indices:
                        entry["manifest_available"] = False
                ingredients.append(entry)
            if ingredients:
                node["ingredients"] = ingredients
            graph.append(node)

        if any(graph):
            units.append(
                ("C2PA assertions and links", {"active_index": indices.get(active), "manifests": graph})
            )
        if tools:
            units.append(("Manifest software", tools))

    for label, key in (
        ("Software", "software_raw"),
        ("Camera manufacturer", "make_raw"),
        ("Camera model", "model_raw"),
        ("Lens model", "lens_model_raw"),
    ):
        if exif.get(key):
            units.append((label, exif[key]))

    if xmp.get("creator_tool_raw") and xmp["creator_tool_raw"] != exif.get("software_raw"):
        units.append(("Creator tool", xmp["creator_tool_raw"]))

    settings = {
        label: exif[key]
        for label, key in (
            ("ISO", "iso"),
            ("F-number", "f_number"),
            ("Exposure seconds", "exposure_time_s"),
            ("Focal length mm", "focal_length_mm"),
        )
        if exif.get(key) is not None
    }
    if settings:
        units.append(("Capture settings", settings))

    dng_version = evidence.get("dng", {}).get("dng_version") or evidence.get("tags", {}).get(
        "IFD0:DNGVersion"
    )
    if dng_version:
        units.append(("DNG version", dng_version))

    return units


def _effective_units(effective: dict) -> list[tuple[str, object]]:
    if "evidence" in effective:
        return selected_provenance(effective["evidence"])
    if "c2pa" not in effective or "metadata" not in effective:
        raise ValueError("Expected legacy provenance evidence or v2 c2pa and metadata fields.")

    # The v2 builder has already applied the mask. Preserve explicit false values.
    units = []
    for key, label in (("c2pa", "C2PA"), ("metadata", "Metadata")):
        fields = {
            name: value
            for name, value in sorted(effective[key].items())
            if value is not None
        }
        if fields:
            units.append((label, fields))
    return units


def effective_to_text(effective: dict, tokenizer, token_budget: int = 512) -> str | None:
    """Serialize effective provenance into a `[PROVENANCE]` block bounded by `token_budget`."""
    if not effective["available"]:
        return None
    selected: dict[str, object] = {}
    omitted = False
    marker = "\n[Additional fields omitted for token budget.]"
    for name, value in _effective_units(effective):
        candidate = {**selected, name: value}
        text = "[PROVENANCE]\n" + provenance_json(candidate)
        if len(tokenizer.encode("\n\n" + text + marker, add_special_tokens=True)) <= token_budget:
            selected = candidate
        else:
            omitted = True
    if not selected:
        return None
    return "[PROVENANCE]\n" + provenance_json(selected) + (marker if omitted else "")


def tokenize_provenance(tokenizer, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    """Tokenize provenance strings without truncation."""
    tokens = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
    return {key: value.to(device) for key, value in tokens.items()}


def pool_provenance(encoder, tokens: dict[str, torch.Tensor], micro_batch: int = 8) -> torch.Tensor:
    """Mean-pool encoder hidden states over non-padding tokens."""
    vectors = []
    for start in range(0, len(tokens["input_ids"]), micro_batch):
        batch = {key: value[start : start + micro_batch] for key, value in tokens.items()}
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        vectors.append((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
    return torch.cat(vectors)


def synthetic_metadata(epoch: int, sample_id, run_seed: int = 42) -> dict:
    """Generate deterministic synthetic EXIF/XMP/DNG metadata for controlled training."""
    seed = random.Random(f"{run_seed}|{epoch}|{sample_id}").getrandbits(256)
    cameras = (
        ("Canon", "EOS 80D", "EF-S 18-135mm f/3.5-5.6 IS USM", (4.0, 5.6, 8.0, 11.0), (18.0, 35.0, 50.0, 85.0)),
        ("NIKON CORPORATION", "NIKON D750", "24-120mm f/4", (4.0, 5.6, 8.0, 11.0), (24.0, 35.0, 50.0, 85.0)),
        ("SONY", "ILCE-7M3", "FE 28-70mm F3.5-5.6 OSS", (5.6, 8.0, 11.0), (28.0, 35.0, 50.0, 70.0)),
        ("FUJIFILM", "X-T3", "XF18-55mmF2.8-4 R LM OIS", (4.0, 5.6, 8.0, 11.0), (18.0, 23.0, 35.0, 55.0)),
        ("Apple", "iPhone 13", "iPhone 13 back dual wide camera", (1.6,), (5.1,)),
    )
    make, model, lens, apertures, focals = cameras[seed % len(cameras)]
    camera = seed // 5 % 4 != 0
    software = ("Adobe Photoshop", "GIMP", "Adobe Lightroom", "ImageMagick", None)[seed // 20 % 5]
    if not camera and software is None:
        software = "ImageMagick"
    iso = (100, 200, 400, 800, 1600, 3200)[seed // 100 % 6] if camera else None
    aperture = apertures[seed // 600 % len(apertures)] if camera else None
    exposure = (1 / 30, 1 / 60, 1 / 125, 1 / 250, 1 / 500, 1 / 1000)[seed // 3600 % 6] if camera else None
    focal = focals[seed // 21600 % len(focals)] if camera else None
    exif = {
        "present": bool(camera or software),
        "make_raw": make if camera else None,
        "model_raw": model if camera else None,
        "lens_model_raw": lens if camera else None,
        "iso": iso,
        "f_number": aperture,
        "exposure_time_s": exposure,
        "focal_length_mm": focal,
        "software_raw": software,
    }
    dng: dict[str, object] = {"present": bool(camera and seed // 108000 % 5 == 0)}
    if dng["present"]:
        dng.update(
            dng_version=[1, 4, 0, 0],
            black_level=512,
            white_level=16383,
            cfa_pattern=[0, 1, 1, 2],
            calibration_illuminant=21,
        )
    return {"exif": exif, "xmp": {"present": bool(software), "creator_tool_raw": software}, "dng": dng}


def synthetic_c2pa(scenario: str, label: int) -> dict:
    """Generate synthetic C2PA manifest according to provenance scenario P1-P4."""
    if scenario == "P1":
        return {"present": False}
    source_type = "digitalCapture" if int(label) == 0 else "trainedAlgorithmicMedia"
    origin = {"action": "c2pa.created", "digitalSourceType": source_type}
    root = {"assertions": [{"label": "c2pa.actions", "data": {"actions": [origin]}}], "ingredients": []}
    if scenario == "P2":
        manifests = {"active": root}
    else:
        active = {
            "assertions": [
                {
                    "label": "c2pa.actions",
                    "data": {"actions": [{"action": "c2pa.opened"}, {"action": "c2pa.edited"}]},
                }
            ],
            "ingredients": [{"relationship": "parentOf", "active_manifest": "origin"}],
        }
        manifests = {"active": active}
        if scenario == "P3":
            manifests["origin"] = root
    return {
        "present": True,
        "manifest": {"active_manifest": "active", "manifests": manifests},
        "origin_resolved": scenario != "P4",
        "parent_manifest_available": scenario == "P3",
    }


def controlled_provenance(
    scenario: str,
    profile: str,
    label: int,
    epoch: int,
    sample_id,
    run_seed: int = 42,
    natural: dict | None = None,
) -> dict:
    """Construct controlled provenance record for a scenario and masking profile."""
    if scenario == "P0":
        return {"available": False, "evidence": None}
    evidence = synthetic_metadata(epoch, sample_id, run_seed)
    if natural is not None:
        for section in ("exif", "xmp", "dng"):
            value = natural.get(section, {})
            if value.get("present"):
                evidence[section] = copy.deepcopy(value)
    evidence["c2pa"] = synthetic_c2pa(scenario, label)
    if profile == "minimal":
        exif = evidence["exif"]
        keep = (
            "present",
            "make_raw",
            "model_raw",
            "iso",
            "f_number",
            "exposure_time_s",
            "focal_length_mm",
            "software_raw",
        )
        evidence["exif"] = {k: exif[k] for k in keep if k in exif}
        xmp = evidence["xmp"]
        evidence["xmp"] = {k: xmp[k] for k in ("present", "creator_tool_raw") if k in xmp}
        evidence.pop("dng", None)
    elif profile == "leaky" and natural is not None:
        if natural.get("tags"):
            evidence["tags"] = copy.deepcopy(natural["tags"])
    return {"available": True, "evidence": evidence}


def rank_key(seed: int, *parts) -> int:
    """Deterministic 128-bit sort key from seed and tuple parts."""
    return random.Random(repr((seed, *parts))).getrandbits(128)


def quotas(n: int, names: tuple[str, ...], ratios: tuple[float, ...]) -> dict[str, int]:
    """Allocate integer quotas matching target ratios via largest-remainder rounding."""
    raw = [n * p for p in ratios]
    counts = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))[: n - sum(counts)]:
        counts[i] += 1
    return dict(zip(names, counts))


def assign_items(ids: list, target: dict[str, int], epoch: int, salt: str, group: str, seed: int = 42) -> dict:
    """Deterministically partition `ids` into categories matching `target` counts."""
    ordered = sorted(ids, key=lambda x: (rank_key(seed, salt, epoch, group, x), x))
    result, pos = {}, 0
    for name, count in target.items():
        for image_id in ordered[pos : pos + count]:
            result[image_id] = name
        pos += count
    return result


def build_epoch(
    epoch: int,
    n_pairs: int = 10017,
    generators: tuple[str, ...] = GENERATORS,
    seed: int = 42,
) -> list[dict]:
    """Build balanced real/AI pairs with rotating generators and controlled provenance for one epoch."""
    groups = {
        g: [i for i in range(n_pairs) if (i + epoch) % len(generators) == j]
        for j, g in enumerate(generators)
    }
    ai_scenarios = {}
    for gen, ids in groups.items():
        ai_scenarios.update(
            assign_items([(i, gen) for i in ids], quotas(len(ids), SCENARIOS, SCENARIO_RATIOS), epoch, "scenario", gen, seed)
        )
    real_target = Counter(ai_scenarios.values())
    real_scenarios = assign_items(
        list(range(n_pairs)), {s: real_target[s] for s in SCENARIOS}, epoch, "scenario", "real", seed
    )

    ai_masks = {}
    for gen, ids in groups.items():
        available = [(i, gen) for i in ids if ai_scenarios[i, gen] != "P0"]
        ai_masks.update(assign_items(available, quotas(len(available), MASKS, MASK_RATIOS), epoch, "mask", gen, seed))
    real_available = [i for i in range(n_pairs) if real_scenarios[i] != "P0"]
    real_mask_target = Counter(ai_masks.values())
    real_masks = assign_items(real_available, {m: real_mask_target[m] for m in MASKS}, epoch, "mask", "real", seed)

    rows = []
    for i in range(n_pairs):
        gen = generators[(i + epoch) % len(generators)]
        for label, scenario, mask in (
            (0, real_scenarios[i], real_masks.get(i, "none")),
            (1, ai_scenarios[i, gen], ai_masks.get((i, gen), "none")),
        ):
            eff = controlled_provenance(scenario, mask, label, epoch, i, seed)
            rows.append(
                {
                    "pair_id": i,
                    "generator": gen if label else None,
                    "label": label,
                    "scenario": scenario,
                    "mask": mask,
                    "effective": eff,
                }
            )
    return rows
