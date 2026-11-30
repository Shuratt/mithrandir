"""
Mithrandir MCP Server — Expose sprite tools to external AI agents via stdio.

Tools:
  prepare_sprite_prompts  → Generate optimised prompts for each RPG pose.
  build_transparent_sprites → Process raw images into transparent pixel-art sprites.
"""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from mithrandir.processor import ProcessorConfig, process_raw_images
from mithrandir.prompts import build_prompts, slugify

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

mcp = FastMCP(
    "mithrandir",
    version="0.1.0",
    description="Local pixel-art sprite processor. Zero API keys.",
)


@mcp.tool()
def prepare_sprite_prompts(character_description: str) -> str:
    """
    Generate optimised image-generation prompts for all standard RPG poses.

    Args:
        character_description: Descriptive text for the character
            (e.g. "Cyberpunk necromancer with rope and sword").

    Returns:
        JSON with slug, raw_dir path, reference image path, and per-pose prompts.
    """
    slug = slugify(character_description)
    raw_dir = PROJECT_ROOT / "img" / "_raw" / slug
    raw_dir.mkdir(parents=True, exist_ok=True)

    pose_prompts = build_prompts(character_description)

    result = {
        "character": character_description,
        "slug": slug,
        "raw_dir": str(raw_dir),
        "reference_image": str(PROJECT_ROOT / "assets" / "reference_style.png"),
        "poses": [
            {
                "pose_id": pp.pose_id,
                "file_prefix": pp.file_prefix,
                "filename": f"{pp.file_prefix}.png",
                "prompt": pp.prompt,
            }
            for pp in pose_prompts
        ],
    }
    return json.dumps(result, indent=2)


@mcp.tool()
def build_transparent_sprites(
    character_description: str,
    input_dir: str | None = None,
    output_dir: str | None = None,
    native_size: int = 64,
    bg_tolerance: int = 30,
    keep_raw: bool = False,
) -> str:
    """
    Process raw AI-generated images into clean, transparent pixel-art sprites.

    Performs background removal, pixel-grid alignment, multi-scale export,
    and spritesheet generation.

    Args:
        character_description: The character prompt (used for directory slug).
        input_dir: Path to raw images. Defaults to img/_raw/<slug>/.
        output_dir: Output path. Defaults to img/<slug>/.
        native_size: Native pixel grid (default 64).
        bg_tolerance: Background colour tolerance (default 30).
        keep_raw: If True, keep raw images after processing.

    Returns:
        JSON with status, output directory, and list of created files.
    """
    slug = slugify(character_description)
    in_dir = Path(input_dir) if input_dir else PROJECT_ROOT / "img" / "_raw" / slug
    out_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "img" / slug

    cfg = ProcessorConfig(
        native_size=native_size,
        bg_tolerance=bg_tolerance,
    )

    result = process_raw_images(in_dir, out_dir, config=cfg)

    if not keep_raw:
        import shutil
        shutil.rmtree(in_dir, ignore_errors=True)
        result["raw_cleaned"] = True

    return json.dumps(result, indent=2)


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
