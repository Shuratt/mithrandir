"""
Mithrandir MCP Server — Expose sprite tools to external AI agents via stdio.

Tools:
  prepare_sprite_prompts       → Optimised SDXL prompts for each RPG pose.
  generate_sprites             → Local generation via SDXL + LoRA (no API).
  build_transparent_sprites    → Process raw images into transparent pixel-art.
  download_models              → Pre-download models to HF cache.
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
    version="0.2.0",
    description="Local pixel-art sprite generator & processor. Zero API keys.",
)


@mcp.tool()
def prepare_sprite_prompts(character_description: str) -> str:
    """
    Generate optimised SDXL image-generation prompts for all standard RPG poses.

    Args:
        character_description: Descriptive text for the character
            (e.g. "Cyberpunk necromancer with rope and sword").

    Returns:
        JSON with slug, raw_dir path, and per-pose prompts ready for SDXL.
    """
    slug = slugify(character_description)
    raw_dir = PROJECT_ROOT / "img" / "_raw" / slug
    raw_dir.mkdir(parents=True, exist_ok=True)

    pose_prompts = build_prompts(character_description)

    result = {
        "character": character_description,
        "slug": slug,
        "raw_dir": str(raw_dir),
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
def generate_sprites(
    character_description: str,
    raw_dir: str | None = None,
    lightning_file: str = "sdxl_lightning_4step_lora.safetensors",
    pixel_weight: float = 0.72,
    steps: int = 4,
    seed: int = 42,
    cpu_offload: bool = False,
    use_idle_reference: bool = True,
) -> str:
    """
    Generate raw sprite images locally using SDXL Base + Lightning LoRA + Pixel Art LoRA.

    No API keys required. Models download from HuggingFace on first call.

    Args:
        character_description: The character prompt text.
        raw_dir: Where to save raw PNGs. Defaults to img/_raw/<slug>/.
        lightning_file: "sdxl_lightning_4step_lora.safetensors" or "8step".
        pixel_weight: Pixel Art LoRA strength (0.0–1.0, default 0.85).
        steps: Inference steps (must match lightning_file: 4 or 8).
        seed: Random seed for reproducibility.
        cpu_offload: Enable model CPU offloading to reduce GPU memory usage.

    Returns:
        JSON with generated file paths.
    """
    from mithrandir.generator import GeneratorConfig, generate_poses

    slug = slugify(character_description)
    out_dir = Path(raw_dir) if raw_dir else PROJECT_ROOT / "img" / "_raw" / slug

    cfg = GeneratorConfig(
        lightning_lora_file=lightning_file,
        pixel_weight=pixel_weight,
        num_steps=steps,
        guidance_scale=0.0,
        seed=seed,
        cpu_offload=cpu_offload,
        use_idle_reference=use_idle_reference,
    )

    pose_prompts = build_prompts(character_description)
    saved = generate_poses(pose_prompts, out_dir, cfg)

    return json.dumps({
        "status": "ok",
        "character": character_description,
        "slug": slug,
        "raw_dir": str(out_dir),
        "generated": [str(p) for p in saved],
    }, indent=2)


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

    cfg = ProcessorConfig(native_size=native_size, bg_tolerance=bg_tolerance)
    result = process_raw_images(in_dir, out_dir, config=cfg)

    if not keep_raw:
        import shutil
        shutil.rmtree(in_dir, ignore_errors=True)
        result["raw_cleaned"] = True

    return json.dumps(result, indent=2)


@mcp.tool()
def download_models(
    lightning_file: str = "sdxl_lightning_4step_lora.safetensors",
) -> str:
    """
    Pre-download all required models to the HuggingFace cache.

    Safe to call multiple times — already-cached files are skipped.

    Args:
        lightning_file: Which Lightning LoRA to download ("4step" or "8step").

    Returns:
        JSON with download status.
    """
    from mithrandir.generator import GeneratorConfig, download_models as _dl

    cfg = GeneratorConfig(lightning_lora_file=lightning_file)
    result = _dl(cfg)
    return json.dumps(result, indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
