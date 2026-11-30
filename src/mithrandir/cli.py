"""
Mithrandir CLI — Agent-ready command-line interface.

Commands:
  prepare-prompts  Generate optimised Nano Banana prompts for each pose.
  build            Process raw images → transparent pixel-art sprites.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

from mithrandir.processor import ProcessorConfig, process_raw_images
from mithrandir.prompts import build_prompts, slugify

app = typer.Typer(
    name="mithrandir",
    help="Local pixel-art sprite processor & spritesheet builder. Zero API keys required.",
    no_args_is_help=True,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # src/mithrandir/../../


def _output_json(data: dict) -> None:
    """Print compact JSON to stdout and exit cleanly."""
    typer.echo(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# prepare-prompts
# ---------------------------------------------------------------------------

@app.command("prepare-prompts")
def prepare_prompts(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Character description."),
    output_json: bool = typer.Option(False, "--json", "-j", help="Output as JSON."),
    raw_base: Optional[Path] = typer.Option(None, "--raw-base", help="Base directory for raw images (default: img/_raw/)."),
) -> None:
    """Generate optimised Nano Banana prompts for all standard RPG poses."""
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
# build
# ---------------------------------------------------------------------------

@app.command("build")
def build(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Character description (used for output directory slug)."),
    input_dir: Optional[Path] = typer.Option(None, "--input-dir", "-i", help="Directory with raw images."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Output directory (default: img/<slug>/)."),
    native_size: int = typer.Option(64, "--native-size", "-n", help="Native pixel grid size."),
    tolerance: int = typer.Option(30, "--tolerance", "-t", help="Background colour tolerance (Euclidean RGB distance)."),
    output_json: bool = typer.Option(False, "--json", "-j", help="Output result as JSON."),
    keep_raw: bool = typer.Option(False, "--keep-raw", help="Don't delete raw images after processing."),
) -> None:
    """Process raw AI-generated images into clean transparent pixel-art sprites."""
    slug = slugify(prompt)

    in_dir = input_dir or (PROJECT_ROOT / "img" / "_raw" / slug)
    out_dir = output_dir or (PROJECT_ROOT / "img" / slug)

    if not in_dir.exists():
        typer.echo(f"Error: input directory not found: {in_dir}", err=True)
        raise typer.Exit(1)

    cfg = ProcessorConfig(
        native_size=native_size,
        bg_tolerance=tolerance,
    )

    try:
        result = process_raw_images(in_dir, out_dir, config=cfg)
    except FileNotFoundError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    # Clean up raw files unless asked to keep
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
