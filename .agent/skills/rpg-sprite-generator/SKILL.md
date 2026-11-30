---
name: rpg-sprite-generator
description: >
  Generate complete RPG character sprite sets from a text description.
  Uses local SDXL + Lightning LoRA + Pixel Art LoRA for generation
  and Mithrandir for post-processing into clean transparent pixel-art
  sprites with spritesheets. Zero API keys required.
---

# RPG Sprite Generator

Generate a full set of RPG character sprites (idle, walk_1, walk_2, attack, cast, hurt)
from a text prompt using a **fully local** pipeline — no API keys, no internet connection
required after first model download.

## Stack

| Component | Model |
|-----------|-------|
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| Speed LoRA | `ByteDance/SDXL-Lightning` (4-step, `sdxl_lightning_4step_lora.safetensors`) |
| Style LoRA | `nerijs/pixel-art-xl` (SDXL-native pixel art) |
| Post-processing | Mithrandir (local Python, Pillow + numpy) |

## Prerequisites

```bash
cd ~/Projects/mithrandir && source .venv/bin/activate
```

PyTorch must be installed (see README). First-run will download models (~7 GB) to `~/.cache/huggingface`.

## Workflow

When the user asks to generate sprites for a character, follow these steps **in order**:

### Step 1 — Generate Images Locally

```bash
mithrandir generate --prompt "<USER_DESCRIPTION>" --json
```

This runs the full SDXL + Lightning + Pixel Art LoRA pipeline locally and saves
6 raw PNG images to `img/_raw/<slug>/`. On first run, models are downloaded automatically.

Options worth knowing:
- `--steps 4` (default) → fastest, uses 4-step Lightning LoRA
- `--steps 8` + `--lightning-file sdxl_lightning_8step_lora.safetensors` → slightly better quality
- `--pixel-weight 0.9` → stronger pixel art style
- `--cpu-offload` → use if running low on unified memory (slower)
- `--seed 42` → reproducible results

### Step 2 — Build Transparent Sprites

```bash
mithrandir build --prompt "<USER_DESCRIPTION>" --json
```

This:
- Removes the white background (flood-fill → 1-bit alpha)
- Aligns to 64×64 pixel grid with nearest-neighbour sampling
- Exports at 1×, 4×, 8× scales
- Builds a horizontal `spritesheet.png` + `manifest.json`
- Cleans up raw files

### Step 3 — Report Results

The JSON output contains all created file paths. Report to the user:
- Output directory path
- Number of poses processed
- Spritesheet path and manifest path

## Full Example

```bash
# Step 1: generate (local SDXL, no API key)
mithrandir generate --prompt "Cyberpunk necromancer with rope and sword" --json

# Step 2: process into transparent sprites
mithrandir build --prompt "Cyberpunk necromancer with rope and sword" --json

# Results: ~/Projects/mithrandir/img/cyberpunk-necromancer-with-rope-and-sword/
#   01_idle.png, 01_idle_4x.png, 01_idle_8x.png
#   02_walk_1.png ...
#   spritesheet.png, spritesheet_4x.png, spritesheet_8x.png
#   manifest.json
```

## First-Time Model Download

On first run, `mithrandir generate` downloads models (~7 GB total).
To pre-download separately:

```bash
mithrandir download-models
```

After that, all generation is 100% offline.

## Style Notes

The pixel art style is enforced at both levels:
- **Prompt level**: SDXL prompts include style constraints + LoRA trigger word `pixel art`
- **Post-processing level**: pixel-grid alignment eliminates sub-pixel AI artefacts
- **Background**: white (#FFFFFF) → clean 1-bit alpha extraction

Target visual: deep navy/black shadows, cyan/ice highlights, 64×64 native grid,
lineless (no black outlines), heroic proportions (not chibi), 3/4 view.
