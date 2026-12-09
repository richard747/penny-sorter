"""Read a Lincoln cent date and mint mark from an obverse crop.

OCR runs on the still, off the preview thread. It is expected to fail on worn
or poorly lit coins; callers record the confidence and move on. Tesseract is
optional: if the binary is missing, the result says so and confidence is 0.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from pennywatch.config import OcrConfig
from pennywatch.synth import COIN_RADIUS_FRAC, rotate_image

# Lower portion of an upright obverse crop. Fractions of the square.
# Kept inside the coin so the black corners outside the disk do not enter OCR.
DATE_BOX = (0.54, 0.46, 0.94, 0.66)  # x0, y0, x1, y1
MINT_BOX = (0.58, 0.66, 0.88, 0.88)

_MINT_LETTERS = ("D", "S", "P")


@dataclass
class OcrResult:
    available: bool
    year: int | None
    mint: str | None
    confidence: float | None
    year_confidence: float
    mint_confidence: float
    raw_year: str = ""
    raw_mint: str = ""
    message: str = ""

    def as_dict(self) -> dict:
        return {
            "available": self.available,
            "year": self.year,
            "mint": self.mint,
            "confidence": None if self.confidence is None else round(float(self.confidence), 4),
            "year_confidence": round(float(self.year_confidence), 4),
            "mint_confidence": round(float(self.mint_confidence), 4),
            "raw_year": self.raw_year,
            "raw_mint": self.raw_mint,
            "message": self.message,
        }


def skipped_reverse() -> OcrResult:
    return OcrResult(
        available=True,
        year=None,
        mint=None,
        confidence=None,
        year_confidence=0.0,
        mint_confidence=0.0,
        message="skipped: the date and mint mark are on the obverse",
    )


def tesseract_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract
    except ImportError:
        return False
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        return False
    return True


def parse_year(text: str, year_min: int = 1909, year_max: int | None = None) -> int | None:
    """Pull the first plausible Lincoln-cent year out of OCR text."""
    if year_max is None:
        year_max = datetime.now().year + 1
    if not text:
        return None
    for match in re.findall(r"\d{4}", text):
        year = int(match)
        if year_min <= year <= year_max:
            return year
    digits = re.sub(r"\D", "", text)
    for index in range(0, max(0, len(digits) - 3)):
        year = int(digits[index : index + 4])
        if year_min <= year <= year_max:
            return year
    return None


def parse_mint(text: str) -> str | None:
    """Return D, S, or P when that is the only mint letter present."""
    if not text:
        return None
    letters = re.findall(r"[PDS]", text.upper())
    unique = list(dict.fromkeys(letters))
    if len(unique) == 1:
        return unique[0]
    return None


def _crop_frac(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    left, top = int(width * x0), int(height * y0)
    right, bottom = int(width * x1), int(height * y1)
    right, bottom = max(right, left + 1), max(bottom, top + 1)
    return image[top:bottom, left:right]


def _prep_glyph(gray: np.ndarray, scale: int = 3) -> np.ndarray:
    if gray.size == 0:
        return gray
    bigger = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(bigger, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Tesseract expects dark glyphs on a light field.
    if float(binary.mean()) < 127:
        binary = cv2.bitwise_not(binary)
    return cv2.copyMakeBorder(binary, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)


def _flatten_outside(gray: np.ndarray) -> np.ndarray:
    """Replace the black corners outside the coin with the field color."""
    height, width = gray.shape
    yy, xx = np.ogrid[:height, :width]
    radius = min(height, width) * COIN_RADIUS_FRAC * 0.98
    inside = (xx - width / 2.0) ** 2 + (yy - height / 2.0) ** 2 <= radius**2
    flat = gray.copy()
    if int(inside.sum()) == 0:
        return flat
    flat[~inside] = int(np.median(gray[inside]))
    return flat


def date_orientation_score(square: np.ndarray) -> float:
    """Higher when the lower-right date box looks like a horizontal text line."""
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY) if square.ndim == 3 else square
    roi = _crop_frac(gray, DATE_BOX)
    if roi.size == 0:
        return 0.0
    _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary > 0).astype(np.float32)
    density = float(ink.mean())
    if density < 0.02 or density > 0.55:
        return 0.0
    row = ink.mean(axis=1)
    col = ink.mean(axis=0)
    return float(row.var() * 5.0 + col.var())


def _bust_leftness(gray: np.ndarray) -> float:
    """Positive when the dark design mass in the upper half sits on the left.

    Lincoln's bust is the large dark shape. The date and mint mark are excluded
    by looking above them, so a heavy mint letter cannot pull the score.
    """
    height, width = gray.shape
    yy, xx = np.ogrid[:height, :width]
    # Tight radius so rim ticks are ignored and the filled bust dominates.
    radius = min(height, width) * 0.22
    inside = (xx - width / 2.0) ** 2 + (yy - height / 2.0) ** 2 <= radius**2
    band = inside & (yy > height * 0.12) & (yy < height * 0.72)
    if int(band.sum()) < 10:
        return 0.0
    median = float(np.median(gray[inside]))
    dark = band & (gray < median - 12)
    count = int(dark.sum())
    if count < 15:
        return 0.0
    _ys, xs = np.where(dark)
    return float((width / 2.0 - float(xs.mean())) / (width / 2.0))


def orient_obverse(square: np.ndarray, step: int) -> tuple[np.ndarray, float, float]:
    """Rotate so the bust is on the left and the date box looks like text."""
    step = max(5, int(step))
    candidates = []
    for angle in range(0, 360, step):
        rotated = square if angle == 0 else rotate_image(square, float(angle))
        gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY) if rotated.ndim == 3 else rotated
        leftness = _bust_leftness(gray)
        date_score = date_orientation_score(rotated) if leftness > 0.05 else 0.0
        candidates.append((leftness, date_score, angle, rotated))
    best_left = max(item[0] for item in candidates)
    close = [item for item in candidates if item[0] >= best_left - 0.02]
    close.sort(key=lambda item: (item[1], item[0]), reverse=True)
    leftness, date_score, angle, rotated = close[0]
    return rotated, float(angle), float(leftness + date_score)


def _ncc(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(np.float32).ravel()
    b = right.astype(np.float32).ravel()
    a = a - float(a.mean())
    b = b - float(b.mean())
    denom = float(np.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))) + 1e-6
    return float(np.dot(a, b) / denom)


def _mint_template(letter: str, size: int = 40) -> np.ndarray:
    """Hershey glyph matching :func:`pennywatch.synth.draw_date` at 128 px."""
    canvas = np.full((96, 96), 255, np.uint8)
    cv2.putText(canvas, letter, (8, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    dark = canvas < 180
    ys, xs = np.where(dark)
    glyph = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.resize(glyph, (size, size), interpolation=cv2.INTER_AREA)


def read_mint_mark(gray: np.ndarray) -> tuple[str | None, float, str]:
    """Match the mint box against D, S, and P templates.

    Returns ``("", confidence, "")`` when the box is blank, ``(None, ...)`` when
    ink is there but no letter wins, otherwise the letter. Real mint marks are
    smaller and more worn than these templates, so a low score stays unknown.
    """
    roi = _crop_frac(gray, MINT_BOX)
    if roi.size == 0:
        return None, 0.0, ""
    dark = roi < 55
    if int(dark.sum()) < 12:
        return "", 0.6, ""
    ys, xs = np.where(dark)
    glyph = roi[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if glyph.shape[0] < 4 or glyph.shape[1] < 4:
        return None, 0.0, ""
    sample = cv2.resize(glyph, (40, 40), interpolation=cv2.INTER_AREA)
    scores = {letter: _ncc(sample, _mint_template(letter)) for letter in _MINT_LETTERS}
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_letter, best_score = ordered[0]
    margin = best_score - ordered[1][1]
    raw = " ".join(f"{letter}:{score:.2f}" for letter, score in ordered)
    if best_score >= 0.55 and margin >= 0.12:
        return best_letter, float(best_score), raw
    return None, float(max(0.0, best_score)), raw


def _tesseract_text(image: np.ndarray, whitelist: str, timeout: int) -> tuple[str, float]:
    import pytesseract
    from pytesseract import Output

    config = f"--psm 7 -c tessedit_char_whitelist={whitelist}"
    try:
        data = pytesseract.image_to_data(
            image,
            config=config,
            output_type=Output.DICT,
            timeout=timeout,
        )
    except RuntimeError as exc:
        return "", 0.0 if "timeout" not in str(exc).lower() else 0.0
    texts = []
    confs = []
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        token = (text or "").strip()
        try:
            conf_value = float(conf)
        except (TypeError, ValueError):
            conf_value = -1
        if token and conf_value >= 0:
            texts.append(token)
            confs.append(conf_value)
    if not texts:
        return "", 0.0
    mean_conf = sum(confs) / len(confs) / 100.0
    return "".join(texts), float(max(0.0, min(1.0, mean_conf)))


def read_date_and_mint(square: np.ndarray, cfg: OcrConfig | None = None) -> OcrResult:
    """OCR an obverse crop. The crop is rotated first so the date sits lower-right."""
    cfg = cfg or OcrConfig()
    if not cfg.enabled:
        return OcrResult(False, None, None, 0.0, 0.0, 0.0, message="ocr disabled in config")
    if not tesseract_available():
        return OcrResult(
            False,
            None,
            None,
            0.0,
            0.0,
            0.0,
            message="tesseract is not installed; date was not read",
        )
    oriented, angle, orient_score = orient_obverse(square, cfg.rotation_step_deg)
    gray_raw = cv2.cvtColor(oriented, cv2.COLOR_BGR2GRAY) if oriented.ndim == 3 else oriented
    gray = _flatten_outside(gray_raw)
    date_roi = _prep_glyph(_crop_frac(gray, DATE_BOX))
    raw_year, year_conf = _tesseract_text(date_roi, "0123456789", cfg.timeout_seconds)
    year = parse_year(raw_year, cfg.date_year_min, cfg.date_year_max)
    if year is None:
        year_conf = min(year_conf, 0.2)
    mint, mint_conf, raw_mint = read_mint_mark(gray)
    if year is None:
        message = f"no year read (orientation {int(angle)}°, score {orient_score:.3f})"
        mint, mint_conf, raw_mint = None, 0.0, ""
    elif mint == "":
        message = "year read; mint box looks empty (Philadelphia / no mint mark)"
    elif mint is None:
        message = "year read; mint mark unclear"
    else:
        message = "year and mint mark read"
    return OcrResult(
        available=True,
        year=year,
        mint=mint,
        confidence=float(year_conf),
        year_confidence=float(year_conf),
        mint_confidence=float(mint_conf),
        raw_year=raw_year,
        raw_mint=raw_mint,
        message=message,
    )
