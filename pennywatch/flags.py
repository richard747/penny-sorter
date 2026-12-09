"""Decide whether a captured cent should wait for a person.

Rules come from config: wheat reverses, dates before the copper/zinc change,
the key-date list, composition mismatches such as a copper-colored 1943, and
low classification or OCR confidence. Variety claims (doubled dies, small
dates, close AM) are prompts to look, not detections. This module cannot see
those dies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pennywatch.config import FlagConfig, KeyDateRule


@dataclass
class Reason:
    code: str
    detail: str

    def as_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail}


@dataclass
class Assessment:
    """What one capture, or a paired obverse plus reverse, currently knows."""

    side: str
    reverse_type: str | None
    classification_confidence: float
    metal: str
    metal_confidence: float
    year: int | None
    mint: str | None
    ocr_confidence: float | None
    guess: str = ""


@dataclass
class FlagDecision:
    flagged: bool
    reasons: list[Reason] = field(default_factory=list)

    @property
    def codes(self) -> list[str]:
        return [reason.code for reason in self.reasons]


def _mint_matches(coin_mint: str | None, rule: KeyDateRule) -> tuple[bool, bool]:
    """Return (matches, matched_via_unknown_mint)."""
    if rule.mint == "any":
        return True, False
    if rule.mint == "none":
        if coin_mint == "":
            return True, False
        if coin_mint is None and rule.match_if_mint_unknown:
            return True, True
        return False, False
    if coin_mint == rule.mint:
        return True, False
    if coin_mint is None and rule.match_if_mint_unknown:
        return True, True
    return False, False


def evaluate_flags(coin: Assessment, cfg: FlagConfig | None = None) -> FlagDecision:
    cfg = cfg or FlagConfig()
    reasons: list[Reason] = []

    if cfg.flag_wheat and coin.reverse_type == "wheat":
        reasons.append(
            Reason(
                "wheat_cent",
                "Reverse looks like a Wheat cent (1909–1958). Wheat cents are the design this rig "
                "is asked to set aside; most are common, and a few dates are not.",
            )
        )

    if (
        cfg.flag_pre_1982_copper
        and coin.year is not None
        and coin.year < cfg.copper_before_year
        and coin.year != 1943
    ):
        detail = (
            f"Dated {coin.year}, so this should be the 95% copper alloy (about 3.1 g), "
            f"not the zinc core used from {cfg.copper_before_year} on. "
            "That is a composition flag, not by itself a rare-date call."
        )
        if coin.metal == "zinc" and coin.metal_confidence >= cfg.metal_confidence_for_mismatch:
            detail += " The color looks light for copper; confirm the date and watch for glare."
        reasons.append(Reason("pre_1982_copper", detail))

    for rule in cfg.key_dates:
        if coin.year != rule.year:
            continue
        matched, via_unknown = _mint_matches(coin.mint, rule)
        if not matched:
            continue
        prefix = f"Possible {rule.label} (mint mark was not read). " if via_unknown else f"{rule.label}. "
        reasons.append(Reason("key_date", prefix + rule.note))

    if cfg.flag_composition_mismatches and coin.year is not None:
        strong_metal = coin.metal_confidence >= cfg.metal_confidence_for_mismatch
        if coin.year == 1943 and coin.metal == "copper" and strong_metal:
            reasons.append(
                Reason(
                    "composition_mismatch",
                    "Dated 1943 but the color looks like copper. Circulating 1943 cents are steel. "
                    "A genuine copper 1943 is a major error; confirm the date and the metal before getting excited.",
                )
            )
        if coin.year == 1944 and coin.metal == "steel" and strong_metal:
            reasons.append(
                Reason(
                    "composition_mismatch",
                    "Dated 1944 but the color looks like steel. Circulating 1944 cents are copper. "
                    "A genuine steel 1944 is a major error; confirm the date and the metal.",
                )
            )

    if cfg.flag_low_classification and coin.classification_confidence < cfg.min_classification_confidence:
        guess = f" Closest schematic was {coin.guess}." if coin.guess else ""
        reasons.append(
            Reason(
                "low_classification_confidence",
                f"Design confidence {coin.classification_confidence:.2f} is below "
                f"{cfg.min_classification_confidence:.2f}.{guess} Needs a look.",
            )
        )

    # OCR confidence applies when this capture is (or includes) an obverse.
    # A reverse has no date, so a skipped OCR is not a low-confidence read.
    if cfg.flag_low_ocr and coin.side in {"obverse", "both", "unknown"}:
        confidence = coin.ocr_confidence
        unreadable = confidence is None or coin.year is None or confidence < cfg.min_ocr_confidence
        if unreadable:
            shown = "n/a" if confidence is None else f"{confidence:.2f}"
            reasons.append(
                Reason(
                    "low_ocr_confidence",
                    f"Date OCR confidence is {shown}. The year or mint mark was not trusted. Needs a look.",
                )
            )

    return FlagDecision(flagged=bool(reasons), reasons=reasons)
