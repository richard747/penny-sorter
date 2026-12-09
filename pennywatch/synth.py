"""Synthetic penny scenes for tests, samples, and built-in class templates.

These are original schematic drawings, not photographs of coins. They give the
template matcher a crisp prototype and give the unit tests something deterministic
to look at. Real coins are photographed by the user and can be dropped into
``references/`` or used to train ``models/penny.npz``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TEMPLATE_SIZE = 128
# Coin radius as a fraction of the square crop. crop_coin() uses the same value
# so a detected penny lands on the same framing as these templates.
COIN_RADIUS_FRAC = 0.46

CLASSES = ("obverse", "wheat", "memorial", "bicentennial", "shield")

COPPER_BGR = (32, 68, 158)
ZINC_BGR = (110, 196, 236)
STEEL_BGR = (148, 150, 152)
INK_BGR = (18, 16, 14)


def coin_color(name: str) -> tuple[int, int, int]:
    return {"copper": COPPER_BGR, "zinc": ZINC_BGR, "steel": STEEL_BGR}[name]


def _canvas(size: int, color: tuple[int, int, int]) -> tuple[np.ndarray, int, int]:
    img = np.zeros((size, size, 3), np.uint8)
    center = size // 2
    radius = int(round(size * COIN_RADIUS_FRAC))
    cv2.circle(img, (center, center), radius, color, -1, lineType=cv2.LINE_AA)
    # Keep the rim brighter than a dark background so thresholding still sees a disk.
    rim = tuple(max(0, int(channel * 0.78)) for channel in color)
    ring = max(2, size // 40)
    cv2.circle(img, (center, center), radius, rim, ring, lineType=cv2.LINE_AA)
    cv2.circle(
        img,
        (center, center),
        int(radius * 0.90),
        rim,
        max(1, ring - 1),
        lineType=cv2.LINE_AA,
    )
    return img, center, radius


def _wheat(img: np.ndarray, center: int, radius: int, thickness: int) -> None:
    # Stay well inside the rim so the bright copper ring remains a clean circle.
    for sign in (-1, 1):
        points = []
        for t in np.linspace(-1.0, 1.0, 16):
            y = center + t * radius * 0.52
            x = center + sign * (radius * 0.30 + radius * 0.05 * np.sin(t * 2.2))
            points.append((int(round(x)), int(round(y))))
        cv2.polylines(
            img, [np.array(points, np.int32)], False, INK_BGR, thickness, cv2.LINE_AA
        )
        for t in np.linspace(-0.8, 0.8, 6):
            y = center + t * radius * 0.52
            x = center + sign * (radius * 0.30 + radius * 0.05 * np.sin(t * 2.2))
            x2 = x + sign * radius * 0.09
            y2 = y - abs(sign) * radius * 0.06
            cv2.line(
                img,
                (int(x), int(y)),
                (int(x2), int(y2)),
                INK_BGR,
                thickness,
                cv2.LINE_AA,
            )
    for frac in (-0.06, 0.06, 0.18):
        y = int(center + radius * frac)
        cv2.line(
            img,
            (int(center - radius * 0.16), y),
            (int(center + radius * 0.16), y),
            INK_BGR,
            thickness,
            cv2.LINE_AA,
        )


def _memorial(img: np.ndarray, center: int, radius: int, thickness: int) -> None:
    top = int(center - radius * 0.62)
    bot = int(center + radius * 0.42)
    left = int(center - radius * 0.34)
    right = int(center + radius * 0.34)
    eave = top + int(radius * 0.22)
    roof = np.array([[left, eave], [center, top], [right, eave]], np.int32)
    cv2.polylines(img, [roof], True, INK_BGR, thickness, cv2.LINE_AA)
    cv2.rectangle(img, (left, eave), (right, bot), INK_BGR, thickness, cv2.LINE_AA)
    columns = 6
    for index in range(columns):
        x = int(left + (index + 0.5) * (right - left) / columns)
        cv2.line(
            img,
            (x, eave + int(radius * 0.10)),
            (x, bot - int(radius * 0.04)),
            INK_BGR,
            thickness,
            cv2.LINE_AA,
        )
    cv2.line(
        img,
        (left - int(radius * 0.10), bot),
        (right + int(radius * 0.10), bot),
        INK_BGR,
        thickness,
        cv2.LINE_AA,
    )
    step = bot + int(radius * 0.12)
    cv2.line(
        img,
        (left - int(radius * 0.18), step),
        (right + int(radius * 0.18), step),
        INK_BGR,
        thickness,
        cv2.LINE_AA,
    )


def _shield(img: np.ndarray, center: int, radius: int, thickness: int) -> None:
    top = int(center - radius * 0.34)
    mid = int(center - radius * 0.12)
    bot = int(center + radius * 0.58)
    left = int(center - radius * 0.42)
    right = int(center + radius * 0.42)
    points = np.array(
        [
            [left, top],
            [right, top],
            [right + int(radius * 0.08), mid],
            [center + int(radius * 0.20), bot],
            [center - int(radius * 0.20), bot],
            [left - int(radius * 0.08), mid],
        ],
        np.int32,
    )
    cv2.polylines(img, [points], True, INK_BGR, thickness, cv2.LINE_AA)
    for frac in (0.32, 0.48, 0.64, 0.80):
        y = int(top + frac * (bot - top))
        inset = int(radius * (0.08 + frac * 0.18))
        cv2.line(
            img,
            (left + inset, y),
            (right - inset, y),
            INK_BGR,
            thickness,
            cv2.LINE_AA,
        )
    cv2.line(img, (center, top + 4), (center, bot - int(radius * 0.12)), INK_BGR, thickness, cv2.LINE_AA)
    banner_top = top - int(radius * 0.16)
    cv2.rectangle(
        img,
        (left + int(radius * 0.04), banner_top),
        (right - int(radius * 0.04), top - 2),
        INK_BGR,
        thickness,
        cv2.LINE_AA,
    )


def _bicentennial(img: np.ndarray, center: int, radius: int, thickness: int) -> None:
    """A log-cabin scene standing in for the 2009 Lincoln bicentennial reverses.

    2009 had four different reverses. One schematic cannot cover them; this
    drawing is only a distinct non-memorial, non-shield scene for the matcher.
    """
    left = int(center - radius * 0.58)
    right = int(center + 2)
    top = int(center - radius * 0.02)
    bot = int(center + radius * 0.62)
    peak = (int((left + right) / 2), int(center - radius * 0.50))
    roof = np.array([[left - 4, top], peak, [right + 4, top]], np.int32)
    cv2.polylines(img, [roof], True, INK_BGR, thickness, cv2.LINE_AA)
    cv2.rectangle(img, (left, top), (right, bot), INK_BGR, thickness, cv2.LINE_AA)
    cv2.rectangle(
        img,
        (int(center - radius * 0.32), int(center + radius * 0.24)),
        (int(center - radius * 0.10), bot),
        INK_BGR,
        thickness,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        img,
        (int(center - radius * 0.50), int(center + radius * 0.08)),
        (int(center - radius * 0.34), int(center + radius * 0.30)),
        INK_BGR,
        thickness,
        cv2.LINE_AA,
    )
    trunk_x = int(center + radius * 0.36)
    cv2.line(
        img,
        (trunk_x, bot),
        (trunk_x, int(center - radius * 0.02)),
        INK_BGR,
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.circle(
        img,
        (trunk_x, int(center - radius * 0.26)),
        int(radius * 0.20),
        INK_BGR,
        thickness,
        cv2.LINE_AA,
    )


def _obverse(img: np.ndarray, center: int, radius: int, thickness: int) -> None:
    """Lincoln-style bust on the left, rim ticks where LIBERTY would sit. No date.

    The bust stays in the left half so the lower-right date box used by OCR is empty
    until :func:`draw_date` fills it.
    """
    # Keep the whole silhouette in the left half so it cannot bleed into the date.
    bust = (int(center - radius * 0.34), int(center - radius * 0.06))
    cv2.ellipse(
        img,
        bust,
        (int(radius * 0.20), int(radius * 0.34)),
        -12,
        0,
        360,
        INK_BGR,
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        img,
        (int(center - radius * 0.18), int(center - radius * 0.16)),
        (int(radius * 0.09), int(radius * 0.11)),
        0,
        0,
        360,
        INK_BGR,
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        img,
        (int(center - radius * 0.36), int(center + radius * 0.30)),
        (int(radius * 0.22), int(radius * 0.10)),
        16,
        200,
        350,
        INK_BGR,
        -1,
        cv2.LINE_AA,
    )
    for angle in range(205, 340, 11):
        rad = np.deg2rad(angle)
        inner = radius * 0.78
        outer = radius * 0.90
        p1 = (int(center + np.cos(rad) * inner), int(center + np.sin(rad) * inner))
        p2 = (int(center + np.cos(rad) * outer), int(center + np.sin(rad) * outer))
        cv2.line(img, p1, p2, INK_BGR, max(1, thickness - 1), cv2.LINE_AA)


def render_class(
    name: str,
    size: int = TEMPLATE_SIZE,
    color: tuple[int, int, int] = COPPER_BGR,
    year: int | None = None,
    mint: str | None = None,
) -> np.ndarray:
    """Return a square BGR schematic of one penny class, coin centered."""
    if name not in CLASSES:
        raise ValueError(f"unknown class {name!r}; expected one of {CLASSES}")
    img, center, radius = _canvas(size, color)
    thickness = max(2, size // 40)
    if name == "wheat":
        _wheat(img, center, radius, thickness)
    elif name == "memorial":
        _memorial(img, center, radius, thickness)
    elif name == "shield":
        _shield(img, center, radius, thickness)
    elif name == "bicentennial":
        _bicentennial(img, center, radius, thickness)
    else:
        _obverse(img, center, radius, thickness)
        if year is not None:
            draw_date(img, year, mint)
    return img


def draw_date(img: np.ndarray, year: int, mint: str | None = None) -> None:
    """Draw a date (and optional mint letter) in the lower-right of an obverse crop.

    The position matches the OCR regions in ``pennywatch.ocr``.
    """
    size = img.shape[0]
    text = str(int(year))
    scale = size / 128.0
    # Both strings sit inside the disk. The mint mark is lower-right of the date,
    # clear of the bust, which is what the OCR boxes expect.
    cv2.putText(
        img,
        text,
        (int(size * 0.56), int(size * 0.62)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 * scale,
        INK_BGR,
        max(1, int(round(scale))),
        cv2.LINE_AA,
    )
    if mint:
        cv2.putText(
            img,
            mint.upper()[:1],
            (int(size * 0.64), int(size * 0.80)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85 * scale,
            INK_BGR,
            max(2, int(round(2 * scale))),
            cv2.LINE_AA,
        )


def rotate_image(image: np.ndarray, angle_deg: float, border: int = 0) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(border, border, border) if image.ndim == 3 else border,
    )


def render_scene(
    design: np.ndarray,
    width: int = 320,
    height: int = 240,
    center: tuple[int, int] | None = None,
    radius: int = 72,
    noise: int = 8,
    seed: int = 0,
    background: int = 14,
) -> np.ndarray:
    """Paste a template onto a dark preview-sized frame. ``radius`` is the coin radius."""
    rng = np.random.default_rng(seed)
    scene = np.full((height, width, 3), background, np.uint8)
    if noise:
        scene = cv2.add(scene, rng.integers(0, noise, (height, width, 1), dtype=np.uint8))
    if center is None:
        center = (width // 2, height // 2)
    src_radius = design.shape[0] * COIN_RADIUS_FRAC
    scale = float(radius) / float(src_radius)
    scaled_side = max(8, int(round(design.shape[0] * scale)))
    sprite = cv2.resize(design, (scaled_side, scaled_side), interpolation=cv2.INTER_AREA)
    _paste_circle(scene, sprite, center)
    return scene


def _paste_circle(background: np.ndarray, sprite: np.ndarray, center: tuple[int, int]) -> None:
    bh, bw = background.shape[:2]
    sh, sw = sprite.shape[:2]
    x0 = int(round(center[0] - sw / 2))
    y0 = int(round(center[1] - sh / 2))
    src_x0 = max(0, -x0)
    src_y0 = max(0, -y0)
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = min(bw, x0 + sw)
    dst_y1 = min(bh, y0 + sh)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)
    mask = np.zeros((sh, sw), np.uint8)
    cv2.circle(
        mask,
        (sw // 2, sh // 2),
        int(round(sw * COIN_RADIUS_FRAC)) + 1,
        255,
        -1,
    )
    roi = background[dst_y0:dst_y1, dst_x0:dst_x1]
    cut = sprite[src_y0:src_y1, src_x0:src_x1]
    cut_mask = mask[src_y0:src_y1, src_x0:src_x1]
    roi[cut_mask > 0] = cut[cut_mask > 0]


def blank_frame(width: int = 320, height: int = 240, noise: int = 8, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scene = np.full((height, width, 3), 14, np.uint8)
    if noise:
        scene = cv2.add(scene, rng.integers(0, noise, (height, width, 1), dtype=np.uint8))
    return scene


def square_frame(width: int = 320, height: int = 240, side: int = 120) -> np.ndarray:
    scene = blank_frame(width, height, noise=4, seed=2)
    x0 = width // 2 - side // 2
    y0 = height // 2 - side // 2
    cv2.rectangle(scene, (x0, y0), (x0 + side, y0 + side), COPPER_BGR, -1)
    return scene


def write_samples(root: Path) -> list[Path]:
    """Write the committed sample set and a short mock-camera sequence."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(name: str, image: np.ndarray) -> None:
        path = root / name
        cv2.imwrite(str(path), image)
        written.append(path)

    save("empty.png", blank_frame())
    save("square.png", square_frame())
    for name in CLASSES:
        color = ZINC_BGR if name == "shield" else COPPER_BGR
        design = render_class(name, color=color)
        save(f"{name}.png", render_scene(design, seed=hash(name) % 10_000))
        save(f"crop_{name}.png", design)
    dated = render_class("obverse", year=1955, mint="D")
    save("obverse_1955d.png", render_scene(dated, seed=1955))
    save("crop_obverse_1955d.png", dated)
    zinc_wheat = render_class("wheat", color=ZINC_BGR)
    save("wheat_zinc.png", render_scene(zinc_wheat, seed=7, radius=68))
    steel = render_class("obverse", color=STEEL_BGR, year=1943, mint=None)
    save("obverse_1943_steel.png", render_scene(steel, seed=1943))

    demo = root / "demo"
    demo.mkdir(exist_ok=True)
    # Blanks between coins must outlast detect.absent_frames (default 4) or the
    # second coin is ignored as "still holding the previous one".
    sequence: list[np.ndarray] = [blank_frame(seed=s) for s in range(3)]
    wheat = render_scene(render_class("wheat"), seed=11, center=(168, 124), radius=70)
    sequence.extend(wheat for _ in range(6))
    sequence.extend(blank_frame(seed=20 + s) for s in range(5))
    shield = render_scene(render_class("shield", color=ZINC_BGR), seed=21, radius=74)
    sequence.extend(shield for _ in range(6))
    sequence.extend(blank_frame(seed=40 + s) for s in range(3))
    for index, frame in enumerate(sequence):
        path = demo / f"frame_{index:02d}.png"
        cv2.imwrite(str(path), frame)
        written.append(path)
    return written
