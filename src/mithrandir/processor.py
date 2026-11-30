"""
Deterministic pixel-art post-processing pipeline.

Takes raw AI-generated images and produces clean, transparent pixel-art sprites:
  1. Background removal via perimeter sampling + flood-fill → 1-bit alpha
  2. Pixel-grid alignment (down-scale to native grid, nearest-neighbor up-scale)
  3. Normalisation: centre sprite in uniform canvas, build spritesheet + manifest
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcessorConfig:
    """All tunables for the processing pipeline."""

    native_size: int = 64
    """Target native pixel-art resolution (square)."""

    upscale_factors: tuple[int, ...] = (1, 4, 8)
    """Export multipliers (1× = native, 4× = 256 px, 8× = 512 px)."""

    bg_tolerance: int = 30
    """Max Euclidean RGB distance to consider a pixel "same as background"."""

    perimeter_sample_ratio: float = 0.25
    """Fraction of perimeter pixels to sample for background colour detection."""

    canvas_padding: float = 0.05
    """Fraction of canvas reserved as padding around the centred sprite."""


# ---------------------------------------------------------------------------
# Background removal
# ---------------------------------------------------------------------------

def _detect_bg_colour(img_arr: np.ndarray, ratio: float = 0.25) -> np.ndarray:
    """Detect background colour by majority-vote on perimeter pixels."""
    h, w = img_arr.shape[:2]
    perimeter: list[np.ndarray] = []

    # top & bottom rows
    perimeter.extend(img_arr[0, :, :3])
    perimeter.extend(img_arr[h - 1, :, :3])
    # left & right columns (excluding corners already counted)
    perimeter.extend(img_arr[1:h - 1, 0, :3])
    perimeter.extend(img_arr[1:h - 1, w - 1, :3])

    peri = np.array(perimeter, dtype=np.float64)

    # Cluster by proximity: pick the colour closest to the median
    median = np.median(peri, axis=0)
    dists = np.linalg.norm(peri - median, axis=1)
    threshold = np.percentile(dists, 75)
    # When all perimeter pixels are identical, threshold == 0 → use <= instead of <
    mask = dists <= max(threshold, 1e-6)
    if not mask.any():
        mask[:] = True
    bg = np.mean(peri[mask], axis=0).astype(np.uint8)
    return bg


def _flood_fill_mask(
    img_arr: np.ndarray,
    bg_colour: np.ndarray,
    tolerance: int,
) -> np.ndarray:
    """
    Create a boolean mask of background pixels reachable from image edges.
    Uses an iterative BFS flood-fill from every border pixel that matches *bg_colour*.
    """
    h, w = img_arr.shape[:2]
    rgb = img_arr[:, :, :3].astype(np.float64)

    # Distance of every pixel from the detected background colour
    diff = np.linalg.norm(rgb - bg_colour.astype(np.float64), axis=2)
    is_bg_candidate = diff <= tolerance

    # BFS from edges
    visited = np.zeros((h, w), dtype=bool)
    queue: list[tuple[int, int]] = []

    # Seed from all border pixels that are bg-candidates
    for x in range(w):
        if is_bg_candidate[0, x]:
            queue.append((0, x))
            visited[0, x] = True
        if is_bg_candidate[h - 1, x]:
            queue.append((h - 1, x))
            visited[h - 1, x] = True
    for y in range(1, h - 1):
        if is_bg_candidate[y, 0]:
            queue.append((y, 0))
            visited[y, 0] = True
        if is_bg_candidate[y, w - 1]:
            queue.append((y, w - 1))
            visited[y, w - 1] = True

    # Iterative BFS
    idx = 0
    while idx < len(queue):
        cy, cx = queue[idx]
        idx += 1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_candidate[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    return visited  # True = background


def remove_background(
    img: Image.Image,
    tolerance: int = 30,
) -> Image.Image:
    """Remove solid-colour background → RGBA with 1-bit alpha."""
    img_rgba = img.convert("RGBA")
    arr = np.array(img_rgba)

    bg_colour = _detect_bg_colour(arr)
    bg_mask = _flood_fill_mask(arr, bg_colour, tolerance)

    # Set alpha: 0 for background, 255 for foreground
    arr[:, :, 3] = np.where(bg_mask, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


# ---------------------------------------------------------------------------
# Pixel-grid alignment
# ---------------------------------------------------------------------------

def _content_bbox(img: Image.Image) -> tuple[int, int, int, int]:
    """Return bounding box (left, upper, right, lower) of non-transparent pixels."""
    arr = np.array(img)
    alpha = arr[:, :, 3]
    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)
    if not rows.any():
        return (0, 0, img.width, img.height)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return (int(cmin), int(rmin), int(cmax) + 1, int(rmax) + 1)


def align_to_grid(
    img: Image.Image,
    native_size: int = 64,
) -> Image.Image:
    """
    Down-scale to the native pixel grid using centre-of-block sampling.

    1. Crop to content bounding box.
    2. Determine block size from the larger dimension.
    3. Sample the centre pixel of each block → native-resolution image.
    """
    bbox = _content_bbox(img)
    cropped = img.crop(bbox)
    cw, ch = cropped.size

    if cw <= native_size and ch <= native_size:
        # Already at or below native — just ensure exact canvas
        canvas = Image.new("RGBA", (native_size, native_size), (0, 0, 0, 0))
        ox = (native_size - cw) // 2
        oy = (native_size - ch) // 2
        canvas.paste(cropped, (ox, oy))
        return canvas

    # Determine block size from the larger dimension
    max_dim = max(cw, ch)
    block = max(1, round(max_dim / native_size))

    arr = np.array(cropped)
    out_h = min(native_size, ch // block)
    out_w = min(native_size, cw // block)
    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)

    for oy in range(out_h):
        for ox in range(out_w):
            # Centre of the block
            sy = oy * block + block // 2
            sx = ox * block + block // 2
            if sy < ch and sx < cw:
                out[oy, ox] = arr[sy, sx]

    result = Image.fromarray(out, "RGBA")

    # Centre in a native_size × native_size canvas
    canvas = Image.new("RGBA", (native_size, native_size), (0, 0, 0, 0))
    paste_x = (native_size - out_w) // 2
    paste_y = (native_size - out_h) // 2
    canvas.paste(result, (paste_x, paste_y))
    return canvas


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_scales(
    img: Image.Image,
    base_path: Path,
    name: str,
    factors: tuple[int, ...] = (1, 4, 8),
) -> list[Path]:
    """Save the image at multiple nearest-neighbour up-scale factors."""
    saved: list[Path] = []
    for factor in factors:
        size = (img.width * factor, img.height * factor)
        scaled = img.resize(size, Image.NEAREST)
        suffix = f"_{factor}x" if factor > 1 else ""
        path = base_path / f"{name}{suffix}.png"
        scaled.save(path, "PNG")
        saved.append(path)
    return saved


def build_spritesheet(
    sprites: Sequence[Image.Image],
    labels: Sequence[str],
) -> tuple[Image.Image, dict]:
    """
    Build a horizontal spritesheet and its manifest.

    All sprites are assumed to be the same size (native_size × native_size).
    Returns (spritesheet_image, manifest_dict).
    """
    if not sprites:
        raise ValueError("No sprites to assemble")

    w, h = sprites[0].size
    sheet = Image.new("RGBA", (w * len(sprites), h), (0, 0, 0, 0))

    frames: list[dict] = []
    for i, (sprite, label) in enumerate(zip(sprites, labels)):
        sheet.paste(sprite, (i * w, 0))
        frames.append({
            "index": i,
            "label": label,
            "x": i * w,
            "y": 0,
            "width": w,
            "height": h,
        })

    manifest = {
        "sprite_width": w,
        "sprite_height": h,
        "frame_count": len(sprites),
        "frames": frames,
    }
    return sheet, manifest


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------

# Standard pose set for RPG characters
POSE_ORDER: list[tuple[str, str]] = [
    ("01_idle", "idle"),
    ("02_walk_1", "walk_1"),
    ("03_walk_2", "walk_2"),
    ("04_attack", "attack"),
    ("05_cast", "cast"),
    ("06_hurt", "hurt"),
]


def process_raw_images(
    input_dir: Path,
    output_dir: Path,
    config: ProcessorConfig | None = None,
) -> dict:
    """
    Full pipeline: take raw images from *input_dir*, produce clean sprites in *output_dir*.

    Raw files are matched to poses by alphabetical order.
    Returns a result dict suitable for JSON serialisation.
    """
    cfg = config or ProcessorConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover raw images
    raw_files = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif")
    )
    if not raw_files:
        raise FileNotFoundError(f"No images found in {input_dir}")

    # Match to poses (use as many as available)
    poses = POSE_ORDER[: len(raw_files)]
    if len(raw_files) > len(POSE_ORDER):
        # Extra files get numbered labels
        for i in range(len(POSE_ORDER), len(raw_files)):
            poses.append((f"{i + 1:02d}_extra_{i - len(POSE_ORDER) + 1}", f"extra_{i - len(POSE_ORDER) + 1}"))

    native_sprites: list[Image.Image] = []
    labels: list[str] = []
    created_files: list[str] = []

    for (file_prefix, label), raw_path in zip(poses, raw_files):
        # 1. Load & remove background
        raw_img = Image.open(raw_path)
        transparent = remove_background(raw_img, tolerance=cfg.bg_tolerance)

        # 2. Align to native pixel grid
        aligned = align_to_grid(transparent, native_size=cfg.native_size)

        # 3. Export at all scale factors
        paths = export_scales(aligned, output_dir, file_prefix, cfg.upscale_factors)
        created_files.extend(str(p) for p in paths)

        native_sprites.append(aligned)
        labels.append(label)

    # 4. Build spritesheet from native-resolution sprites
    sheet, manifest = build_spritesheet(native_sprites, labels)
    sheet_path = output_dir / "spritesheet.png"
    sheet.save(sheet_path, "PNG")
    created_files.append(str(sheet_path))

    # Also save upscaled spritesheets
    for factor in cfg.upscale_factors:
        if factor > 1:
            scaled_sheet = sheet.resize(
                (sheet.width * factor, sheet.height * factor), Image.NEAREST
            )
            sp = output_dir / f"spritesheet_{factor}x.png"
            scaled_sheet.save(sp, "PNG")
            created_files.append(str(sp))

    # 5. Write manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    created_files.append(str(manifest_path))

    return {
        "status": "ok",
        "output_dir": str(output_dir),
        "native_size": cfg.native_size,
        "pose_count": len(native_sprites),
        "files": created_files,
    }
