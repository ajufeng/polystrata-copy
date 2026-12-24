"""Model-quant calibration registry and lookup for Decision Mode.

Calibration is keyed at the model-quant level (plus runtime cold-quantization variant such as
``cold_q2`` when ``--cold-q2-lut`` is active), never loosely by model family. Uncalibrated
model-quant profiles fail closed by default.
"""
from __future__ import annotations

import fnmatch
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

PROMPT_FORMAT = "num_bracket_en"
DEFAULT_REGISTRY = Path(__file__).resolve().parents[1] / "data" / "decision_calibration.json"

_CACHE: dict[tuple[str, int], dict] = {}


@dataclass(frozen=True)
class PresetConfig:
    balanced: bool
    adaptive_margin: float
    threshold: float

    def to_dict(self) -> dict:
        return {
            "balanced": self.balanced,
            "adaptive_margin": self.adaptive_margin,
            "threshold": self.threshold,
        }


@dataclass(frozen=True)
class CalibrationProfile:
    key: str
    variant: str
    prompt_format: str
    temperature: float
    fast: PresetConfig
    standard: PresetConfig
    calibrated: bool = True

    def to_dict(self) -> dict:
        return {
            "calibrated": self.calibrated,
            "key": self.key,
            "variant": self.variant,
            "prompt_format": self.prompt_format,
            "temperature": self.temperature,
            "fast": self.fast.to_dict(),
            "standard": self.standard.to_dict(),
        }


def runtime_variant(engine_args: list[str] | tuple[str, ...] | None) -> str:
    """Return the runtime quantization variant derived from engine flags."""
    args = [str(a) for a in (engine_args or ())]
    return "cold_q2" if "--cold-q2-lut" in args else "default"


def extract_model_filename(engine_args: list[str] | tuple[str, ...] | None) -> str | None:
    """Extract the GGUF/model basename from engine CLI arguments, if present."""
    args = [str(a) for a in (engine_args or ())]
    for flag in ("--model", "--native"):
        for i, tok in enumerate(args):
            if tok == flag and i + 1 < len(args):
                return args[i + 1].replace("\\", "/").rsplit("/", 1)[-1]
            if tok.startswith(flag + "="):
                return tok.split("=", 1)[1].replace("\\", "/").rsplit("/", 1)[-1]
    return None


def registry_path(override: str | Path | None = None) -> Path:
    raw = override if override is not None else os.environ.get("STRATA_DECISION_CALIBRATION")
    return Path(raw) if raw else DEFAULT_REGISTRY


def allow_uncalibrated() -> bool:
    return os.environ.get("STRATA_DECISION_ALLOW_UNCALIBRATED", "").strip().lower() in ("1", "true", "yes", "on")


def _parse_preset(raw: dict, name: str) -> PresetConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"calibration preset '{name}' must be an object")
    balanced = raw.get("balanced")
    margin = raw.get("adaptive_margin")
    threshold = raw.get("threshold")
    if not isinstance(balanced, bool):
        raise ValueError(f"calibration preset '{name}'.balanced must be boolean")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0:
        raise ValueError(f"calibration preset '{name}'.adaptive_margin must be a finite number >= 0")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(f"calibration preset '{name}'.threshold must be in [0, 1]")
    return PresetConfig(balanced=balanced, adaptive_margin=float(margin), threshold=float(threshold))


def load_registry(path: str | Path | None = None) -> dict:
    p = registry_path(path)
    st = p.stat()
    cache_key = (str(p), st.st_mtime_ns)
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("entries"), dict):
        raise ValueError(f"invalid decision calibration registry: {p}")
    _CACHE.clear()
    _CACHE[cache_key] = data
    return data


def _matches_entry(
    entry_key: str,
    entry: dict,
    *,
    model_name: str | None,
    gguf_name: str | None,
) -> bool:
    match = entry.get("match") if isinstance(entry.get("match"), dict) else {}
    globs = [str(g) for g in match.get("gguf_globs", []) if isinstance(g, str) and g.strip()]
    ids = [entry_key.lower()] + [
        str(x).strip().lower() for x in match.get("model_ids", []) if isinstance(x, str) and x.strip()
    ]
    if gguf_name:
        low_gguf = gguf_name.lower()
        # When an actual GGUF file is loaded, require an exact quantization glob match so an
        # uncalibrated quant file cannot inherit another quant's entry through a reused alias.
        return any(fnmatch.fnmatchcase(low_gguf, g.lower()) for g in globs)
    if model_name:
        return model_name.strip().lower() in ids
    return False


def resolve_calibration(
    model_name: str | None,
    engine_args: list[str] | tuple[str, ...] | None = None,
    *,
    path: str | Path | None = None,
) -> CalibrationProfile | None:
    """Resolve the active model-quant calibration profile, or None if uncalibrated."""
    p = registry_path(path)
    if not p.is_file():
        return None
    data = load_registry(p)
    prompt_format = str(data.get("prompt_format") or PROMPT_FORMAT)
    variant = runtime_variant(engine_args)
    gguf_name = extract_model_filename(engine_args)

    for key, entry in data["entries"].items():
        if not isinstance(entry, dict):
            continue
        if not _matches_entry(key, entry, model_name=model_name, gguf_name=gguf_name):
            continue
        variants = entry.get("variants")
        if not isinstance(variants, dict) or variant not in variants:
            return None
        vcfg = variants[variant]
        if not isinstance(vcfg, dict):
            raise ValueError(f"calibration entry '{key}.{variant}' must be an object")
        temp = vcfg.get("temperature")
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp <= 0:
            raise ValueError(f"calibration entry '{key}.{variant}'.temperature must be finite and > 0")
        fast = _parse_preset(vcfg.get("fast"), f"{key}.{variant}.fast")
        standard = _parse_preset(vcfg.get("standard"), f"{key}.{variant}.standard")
        return CalibrationProfile(
            key=key,
            variant=variant,
            prompt_format=prompt_format,
            temperature=float(temp),
            fast=fast,
            standard=standard,
            calibrated=True,
        )
    return None


def uncalibrated_profile(engine_args: list[str] | tuple[str, ...] | None = None) -> CalibrationProfile:
    """Fallback profile used only when STRATA_DECISION_ALLOW_UNCALIBRATED=1 is set for calibration runs."""
    return CalibrationProfile(
        key="uncalibrated",
        variant=runtime_variant(engine_args),
        prompt_format=PROMPT_FORMAT,
        temperature=1.0,
        fast=PresetConfig(balanced=False, adaptive_margin=0.0, threshold=0.85),
        standard=PresetConfig(balanced=True, adaptive_margin=4.0, threshold=0.85),
        calibrated=False,
    )
