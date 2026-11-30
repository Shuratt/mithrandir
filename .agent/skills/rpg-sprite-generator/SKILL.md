---
name: rpg-sprite-generator
description: >
  Generate complete RPG character sprite sets from a text description.
  Uses Nano Banana for image generation and Mithrandir for post-processing
  into clean, transparent pixel-art sprites with spritesheets.
---

# RPG Sprite Generator

Generate a full set of RPG character sprites (idle, walk, attack, cast, hurt)
from a text prompt, using the native **Nano Banana** image generator and the
local **Mithrandir** post-processing pipeline.

## Prerequisites

The `mithrandir` CLI must be installed in the project venv:

```bash
cd ~/Projects/mithrandir && source .venv/bin/activate
```

## Workflow

When the user asks to generate sprites for a character, follow these steps
**exactly in order**:

### Step 1 — Prepare Prompts

Run the CLI to get optimised prompts for all poses:

```bash
cd ~/Projects/mithrandir
mithrandir prepare-prompts --prompt "<USER_DESCRIPTION>" --json
```

This returns JSON with:
- `slug` — the filesystem-safe name
- `raw_dir` — where to save raw generated images
- `reference_image` — path to `assets/reference_style.png`
- `poses[]` — each with `pose_id`, `filename`, and `prompt`

### Step 2 — Generate Images with Nano Banana

For **each pose** in the `poses` array:

1. Use the **image-generator** subagent (Nano Banana) to generate the image.
2. Pass the `prompt` field from the pose as the generation prompt.
3. Pass `reference_image` (`assets/reference_style.png`) as the style reference.
4. Save the resulting image to `<raw_dir>/<filename>` (e.g., `img/_raw/cyberpunk-necromancer/01_idle.png`).

> [!IMPORTANT]
> Generate images **one at a time** in pose order. Each image MUST be saved
> into the `raw_dir` with the exact `filename` from the prompt data.

### Step 3 — Build Sprites

Run the build command to process all raw images:

```bash
mithrandir build --prompt "<USER_DESCRIPTION>" --json
```

This will:
- Remove backgrounds (solid-colour → transparent alpha)
- Align sprites to a 64×64 pixel grid
- Export at 1×, 4×, and 8× scales
- Generate `spritesheet.png` and `manifest.json`
- Clean up raw files

### Step 4 — Report Results

The JSON output contains the list of all created files. Report to the user:
- The output directory path
- Number of poses processed
- Key files: spritesheet, manifest, and individual PNGs

## Style Notes

The reference image (`assets/reference_style.png`) establishes:
- **Lineless pixel art** — no black outlines, contrast-based separation
- **~64×64 native grid** — chunky, readable pixels
- **Deep navy/black shadows** with **cyan/ice highlights**
- **Heroic proportions** (~4.5–5 heads tall, NOT chibi)
- **3/4 dynamic pose**

All prompts are pre-optimised with these style constraints baked in.

## Example

User says: *"Generate sprites for a cyberpunk necromancer with rope and sword"*

```bash
# 1. Get prompts
mithrandir prepare-prompts --prompt "Cyberpunk necromancer with rope and sword" --json

# 2. Generate each pose with Nano Banana (agent does this automatically)

# 3. Build final sprites
mithrandir build --prompt "Cyberpunk necromancer with rope and sword" --json

# 4. Results in: ~/Projects/mithrandir/img/cyberpunk-necromancer-with-rope-and-sword/
```
