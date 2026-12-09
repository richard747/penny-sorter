"""YAML configuration. Missing keys fall back to the defaults in this module.

Lists in the user's file replace the default lists (they are not appended).
Dicts merge recursively. The shipped ``config.yaml`` is the file to edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Labels the shipped config and the in-code fallback must both contain.
# tests/test_flags.py checks the YAML against this tuple.
REQUIRED_KEY_DATE_LABELS = (
    "1909-S / 1909-S VDB",
    "1914-D",
    "1922 no-D",
    "1931-S",
    "1955 doubled die",
    "1969-S doubled die",
    "1972 doubled die",
    "1982 small date",
    "1983 doubled die reverse",
    "1992 close AM",
    "1998 wide AM",
    "1999 wide AM",
    "2000 wide AM",
    "1960 small date",
    "1970-S small date",
)


def _key(year: int, mint: str, label: str, note: str, match_if_mint_unknown: bool = True) -> dict:
    return {
        "year": year,
        "mint": mint,
        "label": label,
        "note": note,
        "match_if_mint_unknown": match_if_mint_unknown,
    }


def default_key_dates() -> list[dict]:
    return [
        _key(
            1909,
            "S",
            "1909-S / 1909-S VDB",
            "Semi-key. Flip to the reverse and look for the VDB initials at the bottom rim; "
            "1909-S VDB is the rare one. A plain 1909-S has no VDB.",
        ),
        _key(
            1914,
            "D",
            "1914-D",
            "Key date. Confirm the mint mark is a real D and not a nick or a filled die.",
        ),
        _key(
            1922,
            "none",
            "1922 no-D",
            "Philadelphia struck no cents in 1922. A missing or very weak D is the 1922 no-D "
            "variety. A strong, clear D is the common 1922-D.",
            match_if_mint_unknown=True,
        ),
        _key(
            1931,
            "S",
            "1931-S",
            "Semi-key wheat cent. Confirm the S mint mark.",
        ),
        _key(
            1955,
            "none",
            "1955 doubled die",
            "The famous doubled die is the Philadelphia coin with no mint mark. Look for "
            "strong doubling on LIBERTY, IN GOD WE TRUST, and the date. 1955-D and 1955-S "
            "are not this variety.",
            match_if_mint_unknown=True,
        ),
        _key(
            1969,
            "S",
            "1969-S doubled die",
            "Check for a doubled-die obverse. A real one has obvious doubling; most 1969-S cents are normal.",
        ),
        _key(
            1972,
            "none",
            "1972 doubled die",
            "The strong doubled-die obverse is the no-mint-mark coin. Compare LIBERTY and IN GOD WE TRUST "
            "with a normal 1972. Minor D and S varieties exist; add a rule if you want those flagged too.",
            match_if_mint_unknown=True,
        ),
        _key(
            1982,
            "any",
            "1982 small date",
            "Transitional year: copper (about 3.1 g) and zinc (about 2.5 g) were both struck, "
            "with large and small dates. The valuable one is the 1982-D small-date copper. "
            "Weigh the coin and compare the date shapes. This app cannot see the die or the weight.",
        ),
        _key(
            1983,
            "none",
            "1983 doubled die reverse",
            "Flip the coin. On a doubled-die reverse, ONE CENT and the other reverse lettering are strongly doubled.",
            match_if_mint_unknown=True,
        ),
        _key(
            1992,
            "any",
            "1992 close AM",
            "On the reverse, the A and M in AMERICA nearly touch (close AM). Normal coins have a wider gap. "
            "Both Philadelphia and Denver close-AM cents exist.",
        ),
        _key(
            1998,
            "none",
            "1998 wide AM",
            "A circulation strike with a wide gap between A and M in AMERICA. Proofs normally have the wide spacing; "
            "a business strike with it is the variety.",
            match_if_mint_unknown=True,
        ),
        _key(
            1999,
            "none",
            "1999 wide AM",
            "Wide AM in AMERICA on the reverse of a circulation strike. Confirm it is not a proof.",
            match_if_mint_unknown=True,
        ),
        _key(
            2000,
            "none",
            "2000 wide AM",
            "Wide AM in AMERICA on the reverse of a circulation strike. Confirm it is not a proof.",
            match_if_mint_unknown=True,
        ),
        _key(
            1960,
            "any",
            "1960 small date",
            "Compare the date with a large-date 1960. Small dates exist for both 1960 and 1960-D; "
            "the Philadelphia small date is the better of the two.",
        ),
        _key(
            1970,
            "S",
            "1970-S small date",
            "Small-date 1970-S. The large-date 1970-S is common. Compare the 7 and the 0.",
        ),
    ]


def default_config_dict() -> dict[str, Any]:
    return {
        "camera": {
            "backend": "auto",
            "mock_dir": "samples/demo",
            "loop": False,
            "preview_size": [320, 240],
            "still_size": [1600, 1200],
            "preview_interval_ms": 100,
            "swap_rb": False,
            "focus_mode": "continuous",
            "lens_position": None,
            "controls": {},
        },
        "detect": {
            "background": "dark",
            "min_radius_frac": 0.12,
            "max_radius_frac": 0.48,
            "min_circularity": 0.80,
            "min_contrast": 25,
            "stability_frames": 5,
            "stability_center_px": 8,
            "stability_radius_px": 6,
            "absent_frames": 4,
            "busy_cooldown_frames": 8,
            "hough_dp": 1.2,
            "hough_param1": 80,
            "hough_param2": 28,
        },
        "classify": {
            "template_size": 128,
            "rotation_step_deg": 10,
            "min_score": 0.55,
            "min_confidence": 0.34,
            "model_path": "models/penny.npz",
            "references_dir": "references",
            "max_references_per_class": 6,
            "metal_steel_max_saturation": 45,
            "metal_zinc_min_value": 175,
            "metal_copper_max_hue": 22,
            "metal_copper_min_saturation": 70,
        },
        "ocr": {
            "enabled": True,
            "rotation_step_deg": 5,
            "date_year_min": 1909,
            "date_year_max": None,
            "timeout_seconds": 8,
            "min_year_confidence": 0.40,
        },
        "flags": {
            "flag_wheat": True,
            "flag_pre_1982_copper": True,
            "copper_before_year": 1982,
            "flag_low_classification": True,
            "min_classification_confidence": 0.45,
            "flag_low_ocr": True,
            "min_ocr_confidence": 0.40,
            "flag_composition_mismatches": True,
            "metal_confidence_for_mismatch": 0.55,
            "key_dates": default_key_dates(),
        },
        "pairing": {
            "enabled": True,
            "window_seconds": 25,
        },
        "storage": {
            "dir": "data",
            "retain_unflagged_images": True,
        },
        "web": {
            "host": "0.0.0.0",
            "port": 8080,
        },
    }


def _merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _merge(base[key], value) if key in base else value
        return merged
    return override


@dataclass
class CameraConfig:
    backend: str = "auto"
    mock_dir: str = "samples/demo"
    loop: bool = False
    preview_size: tuple[int, int] = (320, 240)
    still_size: tuple[int, int] = (1600, 1200)
    preview_interval_ms: int = 100
    swap_rb: bool = False
    focus_mode: str = "continuous"
    lens_position: float | None = None
    controls: dict = field(default_factory=dict)


@dataclass
class DetectConfig:
    background: str = "dark"
    min_radius_frac: float = 0.12
    max_radius_frac: float = 0.48
    min_circularity: float = 0.80
    min_contrast: float = 25
    stability_frames: int = 5
    stability_center_px: float = 8
    stability_radius_px: float = 6
    absent_frames: int = 4
    busy_cooldown_frames: int = 8
    hough_dp: float = 1.2
    hough_param1: float = 80
    hough_param2: float = 28


@dataclass
class ClassifyConfig:
    template_size: int = 128
    rotation_step_deg: int = 10
    min_score: float = 0.55
    min_confidence: float = 0.34
    model_path: str = "models/penny.npz"
    references_dir: str = "references"
    max_references_per_class: int = 6
    metal_steel_max_saturation: float = 45
    metal_zinc_min_value: float = 175
    metal_copper_max_hue: float = 22
    metal_copper_min_saturation: float = 70


@dataclass
class OcrConfig:
    enabled: bool = True
    rotation_step_deg: int = 5
    date_year_min: int = 1909
    date_year_max: int | None = None
    timeout_seconds: int = 8
    min_year_confidence: float = 0.40


@dataclass
class KeyDateRule:
    year: int
    mint: str
    label: str
    note: str
    match_if_mint_unknown: bool = True

    @staticmethod
    def from_dict(raw: dict) -> KeyDateRule:
        mint = str(raw.get("mint", "any")).strip()
        if mint.lower() in {"none", "no", "plain", "p-none"}:
            mint = "none"
        elif mint.lower() == "any" or mint == "":
            mint = "any"
        else:
            mint = mint.upper()
        return KeyDateRule(
            year=int(raw["year"]),
            mint=mint,
            label=str(raw.get("label") or f"{raw['year']}-{mint}"),
            note=str(raw.get("note") or "Listed in the key-date config. Inspect it by hand."),
            match_if_mint_unknown=bool(raw.get("match_if_mint_unknown", True)),
        )


def _default_key_date_rules() -> list[KeyDateRule]:
    return [KeyDateRule.from_dict(item) for item in default_key_dates()]


@dataclass
class FlagConfig:
    flag_wheat: bool = True
    flag_pre_1982_copper: bool = True
    copper_before_year: int = 1982
    flag_low_classification: bool = True
    min_classification_confidence: float = 0.45
    flag_low_ocr: bool = True
    min_ocr_confidence: float = 0.40
    flag_composition_mismatches: bool = True
    metal_confidence_for_mismatch: float = 0.55
    key_dates: list[KeyDateRule] = field(default_factory=_default_key_date_rules)


@dataclass
class PairingConfig:
    enabled: bool = True
    window_seconds: float = 25


@dataclass
class StorageConfig:
    dir: str = "data"
    retain_unflagged_images: bool = True


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8080


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    flags: FlagConfig = field(default_factory=FlagConfig)
    pairing: PairingConfig = field(default_factory=PairingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    web: WebConfig = field(default_factory=WebConfig)


def _pair(values: list, fallback: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        return fallback
    return int(values[0]), int(values[1])


def _flags_from(raw: dict) -> FlagConfig:
    rules_raw = raw.get("key_dates")
    if rules_raw is None:
        rules = [KeyDateRule.from_dict(item) for item in default_key_dates()]
    else:
        rules = [KeyDateRule.from_dict(item) for item in rules_raw]
    return FlagConfig(
        flag_wheat=bool(raw.get("flag_wheat", True)),
        flag_pre_1982_copper=bool(raw.get("flag_pre_1982_copper", True)),
        copper_before_year=int(raw.get("copper_before_year", 1982)),
        flag_low_classification=bool(raw.get("flag_low_classification", True)),
        min_classification_confidence=float(raw.get("min_classification_confidence", 0.45)),
        flag_low_ocr=bool(raw.get("flag_low_ocr", True)),
        min_ocr_confidence=float(raw.get("min_ocr_confidence", 0.40)),
        flag_composition_mismatches=bool(raw.get("flag_composition_mismatches", True)),
        metal_confidence_for_mismatch=float(raw.get("metal_confidence_for_mismatch", 0.55)),
        key_dates=rules,
    )


def config_from_dict(raw: dict) -> AppConfig:
    camera = raw.get("camera") or {}
    detect = raw.get("detect") or {}
    classify = raw.get("classify") or {}
    ocr = raw.get("ocr") or {}
    pairing = raw.get("pairing") or {}
    storage = raw.get("storage") or {}
    web = raw.get("web") or {}
    lens = camera.get("lens_position", None)
    return AppConfig(
        camera=CameraConfig(
            backend=str(camera.get("backend", "auto")),
            mock_dir=str(camera.get("mock_dir", "samples/demo")),
            loop=bool(camera.get("loop", False)),
            preview_size=_pair(camera.get("preview_size"), (320, 240)),
            still_size=_pair(camera.get("still_size"), (1600, 1200)),
            preview_interval_ms=int(camera.get("preview_interval_ms", 100)),
            swap_rb=bool(camera.get("swap_rb", False)),
            focus_mode=str(camera.get("focus_mode", "continuous")),
            lens_position=None if lens is None else float(lens),
            controls=dict(camera.get("controls") or {}),
        ),
        detect=DetectConfig(
            background=str(detect.get("background", "dark")),
            min_radius_frac=float(detect.get("min_radius_frac", 0.12)),
            max_radius_frac=float(detect.get("max_radius_frac", 0.48)),
            min_circularity=float(detect.get("min_circularity", 0.80)),
            min_contrast=float(detect.get("min_contrast", 25)),
            stability_frames=int(detect.get("stability_frames", 5)),
            stability_center_px=float(detect.get("stability_center_px", 8)),
            stability_radius_px=float(detect.get("stability_radius_px", 6)),
            absent_frames=int(detect.get("absent_frames", 4)),
            busy_cooldown_frames=int(detect.get("busy_cooldown_frames", 8)),
            hough_dp=float(detect.get("hough_dp", 1.2)),
            hough_param1=float(detect.get("hough_param1", 80)),
            hough_param2=float(detect.get("hough_param2", 28)),
        ),
        classify=ClassifyConfig(
            template_size=int(classify.get("template_size", 128)),
            rotation_step_deg=int(classify.get("rotation_step_deg", 10)),
            min_score=float(classify.get("min_score", classify.get("min_ncc", 0.55))),
            min_confidence=float(classify.get("min_confidence", 0.34)),
            model_path=str(classify.get("model_path", "models/penny.npz")),
            references_dir=str(classify.get("references_dir", "references")),
            max_references_per_class=int(classify.get("max_references_per_class", 6)),
            metal_steel_max_saturation=float(classify.get("metal_steel_max_saturation", 45)),
            metal_zinc_min_value=float(classify.get("metal_zinc_min_value", 175)),
            metal_copper_max_hue=float(classify.get("metal_copper_max_hue", 22)),
            metal_copper_min_saturation=float(classify.get("metal_copper_min_saturation", 70)),
        ),
        ocr=OcrConfig(
            enabled=bool(ocr.get("enabled", True)),
            rotation_step_deg=int(ocr.get("rotation_step_deg", 5)),
            date_year_min=int(ocr.get("date_year_min", 1909)),
            date_year_max=None if ocr.get("date_year_max") in (None, "null") else int(ocr.get("date_year_max")),
            timeout_seconds=int(ocr.get("timeout_seconds", 8)),
            min_year_confidence=float(ocr.get("min_year_confidence", 0.40)),
        ),
        flags=_flags_from(raw.get("flags") or {}),
        pairing=PairingConfig(
            enabled=bool(pairing.get("enabled", True)),
            window_seconds=float(pairing.get("window_seconds", 25)),
        ),
        storage=StorageConfig(
            dir=str(storage.get("dir", "data")),
            retain_unflagged_images=bool(storage.get("retain_unflagged_images", True)),
        ),
        web=WebConfig(
            host=str(web.get("host", "0.0.0.0")),
            port=int(web.get("port", 8080)),
        ),
    )


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load ``path``, or ``./config.yaml`` when it exists, otherwise built-in defaults."""
    data = default_config_dict()
    chosen: Path | None
    if path is not None:
        chosen = Path(path)
        if not chosen.is_file():
            raise FileNotFoundError(f"config not found: {chosen}")
    else:
        candidate = Path("config.yaml")
        chosen = candidate if candidate.is_file() else None
    if chosen is not None:
        loaded = yaml.safe_load(chosen.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config {chosen} must be a mapping")
        data = _merge(data, loaded)
    return config_from_dict(data)
