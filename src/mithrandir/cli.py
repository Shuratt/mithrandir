"""
Mithrandir CLI — Agent-ready command-line interface.

Commands:
  prepare-prompts   Generate optimised SDXL prompts for each pose.
  generate          Generate raw sprite images locally (SDXL + LoRA, no API).
  build             Process raw images → transparent pixel-art sprites.
  download-models   Pre-download all required models to HF cache.
  info              Show project paths and config.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer

from mithrandir.processor import ProcessorConfig, process_raw_images
from mithrandir.prompts import build_prompts, slugify

app = typer.Typer(
    name="mithrandir",
    help="Local pixel-art sprite generator & processor. Zero API keys required.",
    no_args_is_help=True,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # src/mithrandir/../../


def _output_json(data: dict) -> None:
    typer.echo(json.dumps(data, indent=2))


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=level,
        stream=sys.stderr,
    )


# ---------------------------------------------------------------------------
# prepare-prompts
# ---------------------------------------------------------------------------

@app.command("prepare-prompts")
def prepare_prompts(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Character description."),
    output_json: bool = typer.Option(False, "--json", "-j", help="Output as JSON."),
    raw_base: Optional[Path] = typer.Option(None, "--raw-base", help="Base dir for raw images (default: img/_raw/)."),
) -> None:
    """Generate optimised SDXL prompts for all standard RPG poses."""
    slug = slugify(prompt)
    base = raw_base or (PROJECT_ROOT / "img" / "_raw")
    raw_dir = base / slug
    raw_dir.mkdir(parents=True, exist_ok=True)

    pose_prompts = build_prompts(prompt)

    if output_json:
        _output_json({
            "character": prompt,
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
        })
    else:
        typer.echo(f"Character: {prompt}")
        typer.echo(f"Slug:      {slug}")
        typer.echo(f"Raw dir:   {raw_dir}")
        typer.echo()
        for pp in pose_prompts:
            typer.echo(f"[{pp.file_prefix}] {pp.pose_id}")
            typer.echo(f"  {pp.prompt}")
            typer.echo()


# ---------------------------------------------------------------------------
# generate  (local SDXL + LoRA — no API key required)
# ---------------------------------------------------------------------------

@app.command("generate")
def generate(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Character description."),
    raw_base: Optional[Path] = typer.Option(None, "--raw-base", help="Base dir for raw images."),
    output_json: bool = typer.Option(False, "--json", "-j", help="Output result as JSON."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    # Model options
    base_model: str = typer.Option(
        "stabilityai/stable-diffusion-xl-base-1.0",
        "--base-model", help="SDXL base model repo ID.",
    ),
    lightning_repo: str = typer.Option(
        "ByteDance/SDXL-Lightning", "--lightning-repo",
    ),
    lightning_file: str = typer.Option(
        "sdxl_lightning_4step_lora.safetensors", "--lightning-file",
        help="Lightning LoRA weight file (4step or 8step).",
    ),
    pixel_repo: str = typer.Option(
        "nerijs/pixel-art-xl", "--pixel-repo",
        help="Pixel Art LoRA repo ID (must be SDXL-based).",
    ),
    pixel_file: str = typer.Option(
        "pixel-art-xl.safetensors", "--pixel-file",
    ),
    pixel_weight: float = typer.Option(0.72, "--pixel-weight", help="Pixel Art LoRA strength [0–1]."),
    # Inference options
    steps: int = typer.Option(4, "--steps", "-s", help="Inference steps (4 or 8 for Lightning)."),
    seed: Optional[int] = typer.Option(42, "--seed", help="Random seed (use -1 for random)."),
    image_size: int = typer.Option(1024, "--size", help="Output image size (px)."),
    cpu_offload: bool = typer.Option(False, "--cpu-offload", help="Offload model to CPU RAM."),
    skip_existing: bool = typer.Option(True, "--skip-existing/--overwrite"),
    use_ref: bool = typer.Option(True, "--use-ref/--no-ref", help="Use 01_idle.png as Img2Img reference for poses 2..N."),
    ref_strength_walk: float = typer.Option(0.65, "--ref-strength-walk", help="Img2Img strength for walk poses."),
    ref_strength_action: float = typer.Option(0.78, "--ref-strength-action", help="Img2Img strength for attack/cast/hurt."),
) -> None:
    """
    Generate raw sprite images locally using SDXL Base + Lightning LoRA + Pixel Art LoRA.

    No API keys required. Models are downloaded from HuggingFace on first run
    and cached in ~/.cache/huggingface for subsequent runs.

    Example:
        mithrandir generate --prompt "Fire mage with staff"
    """
    _setup_logging(verbose)

    from mithrandir.generator import GeneratorConfig, generate_poses

    slug = slugify(prompt)
    raw_dir = (raw_base or (PROJECT_ROOT / "img" / "_raw")) / slug
    raw_dir.mkdir(parents=True, exist_ok=True)

    actual_seed = None if (seed is not None and seed < 0) else seed
    # Lightning 4-step → 4 steps, 8-step → 8 steps (auto-detect from filename)
    actual_steps = steps
    if "4step" in lightning_file and steps == 8:
        typer.echo("⚠  Detected 4-step Lightning LoRA — overriding --steps to 4", err=True)
        actual_steps = 4
    elif "8step" in lightning_file and steps == 4:
        typer.echo("⚠  Detected 8-step Lightning LoRA — overriding --steps to 8", err=True)
        actual_steps = 8

    cfg = GeneratorConfig(
        base_model_id=base_model,
        lightning_lora_repo=lightning_repo,
        lightning_lora_file=lightning_file,
        pixel_lora_repo=pixel_repo,
        pixel_lora_file=pixel_file,
        pixel_weight=pixel_weight,
        num_steps=actual_steps,
        guidance_scale=0.0,  # Always 0 for Lightning
        image_size=image_size,
        seed=actual_seed,
        cpu_offload=cpu_offload,
        attention_slicing=True,
        use_idle_reference=use_ref,
        ref_strength_walk=ref_strength_walk,
        ref_strength_action=ref_strength_action,
    )

    pose_prompts = build_prompts(prompt)

    if not output_json:
        typer.echo(f"🎨 Generating {len(pose_prompts)} poses for: {prompt}")
        typer.echo(f"   Model:     {base_model}")
        typer.echo(f"   Lightning: {lightning_file}  ({actual_steps} steps)")
        typer.echo(f"   PixelArt:  {pixel_file}  (weight={pixel_weight})")
        typer.echo(f"   Raw dir:   {raw_dir}")
        typer.echo()

    def _progress(done, total, pose_id):
        if not output_json:
            typer.echo(f"  [{done}/{total}] ✓ {pose_id}")

    # Check if all poses already exist when skip_existing is enabled
    if skip_existing and all((raw_dir / f"{pp.file_prefix}.png").exists() for pp in pose_prompts):
        result = {"status": "ok", "skipped_all": True, "raw_dir": str(raw_dir)}
        if output_json:
            _output_json(result)
        else:
            typer.echo("All poses already exist. Run with --overwrite to regenerate.")
        return

    saved = generate_poses(
        pose_prompts=pose_prompts,
        raw_dir=raw_dir,
        config=cfg,
        progress_callback=_progress,
        skip_existing=skip_existing,
    )

    result = {
        "status": "ok",
        "character": prompt,
        "slug": slug,
        "raw_dir": str(raw_dir),
        "generated": [str(p) for p in saved],
    }

    if output_json:
        _output_json(result)
    else:
        typer.echo(f"\n✅ Generated {len(saved)} images → {raw_dir}")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

@app.command("build")
def build(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Character description."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory with raw images."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Output directory."),
    native_size: int = typer.Option(64, "--native-size", "-n", help="Native pixel grid size."),
    tolerance: int = typer.Option(30, "--tolerance", "-t", help="Background colour tolerance."),
    output_json: bool = typer.Option(False, "--json", "-j", help="Output result as JSON."),
    keep_raw: bool = typer.Option(False, "--keep-raw", help="Keep raw images after processing."),
) -> None:
    """Process raw AI-generated images into clean transparent pixel-art sprites."""
    slug = slugify(prompt)
    in_dir = input_dir or (PROJECT_ROOT / "img" / "_raw" / slug)
    out_dir = output_dir or (PROJECT_ROOT / "img" / slug)

    if not in_dir.exists():
        typer.echo(f"Error: input directory not found: {in_dir}", err=True)
        raise typer.Exit(1)

    cfg = ProcessorConfig(native_size=native_size, bg_tolerance=tolerance)

    try:
        result = process_raw_images(in_dir, out_dir, config=cfg)
    except FileNotFoundError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    if not keep_raw:
        import shutil
        shutil.rmtree(in_dir, ignore_errors=True)
        result["raw_cleaned"] = True

    if output_json:
        _output_json(result)
    else:
        typer.echo(f"✅ Built {result['pose_count']} sprites → {result['output_dir']}")
        for f in result["files"]:
            typer.echo(f"   {f}")


# ---------------------------------------------------------------------------
# download-models  (pre-flight cache)
# ---------------------------------------------------------------------------

@app.command("download-models")
def download_models(
    base_model: str = typer.Option("stabilityai/stable-diffusion-xl-base-1.0", "--base-model"),
    lightning_repo: str = typer.Option("ByteDance/SDXL-Lightning", "--lightning-repo"),
    lightning_file: str = typer.Option("sdxl_lightning_4step_lora.safetensors", "--lightning-file"),
    pixel_repo: str = typer.Option("nerijs/pixel-art-xl", "--pixel-repo"),
    pixel_file: str = typer.Option("pixel-art-xl.safetensors", "--pixel-file"),
    output_json: bool = typer.Option(False, "--json", "-j"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """
    Pre-download all required models to the HuggingFace cache.

    Safe to run multiple times — already-cached files are skipped.
    After this command, 'mithrandir generate' works fully offline.
    """
    _setup_logging(verbose)
    from mithrandir.generator import GeneratorConfig, download_models as _dl

    cfg = GeneratorConfig(
        base_model_id=base_model,
        lightning_lora_repo=lightning_repo,
        lightning_lora_file=lightning_file,
        pixel_lora_repo=pixel_repo,
        pixel_lora_file=pixel_file,
    )

    if not output_json:
        typer.echo("⬇  Downloading models to HuggingFace cache…")
        typer.echo(f"   SDXL Base:    {base_model}")
        typer.echo(f"   Lightning:    {lightning_repo}/{lightning_file}")
        typer.echo(f"   Pixel Art:    {pixel_repo}/{pixel_file}")
        typer.echo()

    result = _dl(cfg)

    if output_json:
        _output_json(result)
    else:
        typer.echo("✅ All models downloaded and cached.")
        for item in result.get("downloaded", []):
            typer.echo(f"   {item}")


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------

@app.command("info")
def info() -> None:
    """Show project paths and configuration."""
    _output_json({
        "project_root": str(PROJECT_ROOT),
        "assets_dir": str(PROJECT_ROOT / "assets"),
        "reference_style": str(PROJECT_ROOT / "assets" / "reference_style.png"),
        "img_dir": str(PROJECT_ROOT / "img"),
        "raw_dir": str(PROJECT_ROOT / "img" / "_raw"),
    })


if __name__ == "__main__":
    app()
