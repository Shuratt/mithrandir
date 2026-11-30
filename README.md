# 🧙 Mithrandir

**Local pixel-art sprite generator & processor for macOS.**
Zero API keys. 100% offline. Agent-ready.

<p align="center">
  <img src="assets/reference_style.png" width="200" alt="Reference pixel-art style">
</p>

## Overview

Mithrandir generates RPG character sprite sets entirely on your local machine:

1. **Generate** — SDXL Base + Lightning LoRA + Pixel Art LoRA (via `diffusers`)
2. **Process** — Background removal, pixel-grid alignment, multi-scale export, spritesheet

No external API, no cloud, no subscriptions. Everything runs on Apple Silicon via MPS.

## Stack

| Component | Model / Library |
|-----------|----------------|
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| Speed LoRA | `ByteDance/SDXL-Lightning` (4-step or 8-step) |
| Style LoRA | `nerijs/pixel-art-xl` (SDXL-native — NOT SD 1.5 / Flux) |
| Processing | `Pillow` + `numpy` (1-bit alpha, nearest-neighbour) |
| CLI | `typer` |
| Agent | MCP stdio server + Antigravity Agent Skill |

## Quick Start

```bash
# 1. Setup
cd ~/Projects/mithrandir
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Generate sprites (downloads models on first run, ~7 GB)
mithrandir generate --prompt "Cyberpunk necromancer with rope and sword"

# 3. Process into transparent pixel-art sprites
mithrandir build --prompt "Cyberpunk necromancer with rope and sword"

# Results in: img/cyberpunk-necromancer-with-rope-and-sword/
```

## Full Workflow

```
User prompt
    │
    ▼
mithrandir generate          ← SDXL + Lightning LoRA + Pixel Art LoRA
    │                           (runs locally on MPS/CUDA/CPU)
    │  saves 6 raw PNGs to img/_raw/<slug>/
    ▼
mithrandir build             ← Pillow + numpy post-processing
    │
    ├─ Background removal (perimeter flood-fill → 1-bit alpha)
    ├─ Pixel-grid alignment (64×64 native, block centre sampling)
    ├─ Multi-scale export (1×, 4×, 8× — nearest-neighbour)
    └─ Spritesheet + manifest.json
```

## CLI Reference

### `mithrandir generate`

```bash
mithrandir generate --prompt "Fire mage with staff"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--steps` | `4` | Inference steps (4 = 4-step Lightning, 8 = 8-step) |
| `--lightning-file` | `sdxl_lightning_4step_lora.safetensors` | 4-step or 8-step |
| `--pixel-weight` | `0.85` | Pixel Art LoRA strength |
| `--seed` | `42` | Reproducible seed (-1 = random) |
| `--size` | `1024` | Output image size in pixels |
| `--cpu-offload` | `false` | Offload to CPU RAM (less VRAM, slower) |
| `--overwrite` | — | Regenerate even if file exists |
| `--json` | — | JSON output for agent consumption |

### `mithrandir build`

```bash
mithrandir build --prompt "Fire mage with staff" --json
```

| Flag | Default | Description |
|------|---------|-------------|
| `--native-size` | `64` | Native pixel grid size |
| `--tolerance` | `30` | Background colour tolerance |
| `--keep-raw` | `false` | Don't delete raw images |

### `mithrandir download-models`

Pre-download all models before going offline:

```bash
mithrandir download-models
```

### `mithrandir prepare-prompts`

Inspect the SDXL prompts for a character without generating:

```bash
mithrandir prepare-prompts --prompt "Fire mage with staff" --json
```

## Output Structure

```
img/<slug>/
├── 01_idle.png          # 1× native (64×64), transparent PNG
├── 01_idle_4x.png       # 4× upscaled (256×256)
├── 01_idle_8x.png       # 8× upscaled (512×512)
├── 02_walk_1.png
├── 02_walk_1_4x.png
├── 02_walk_1_8x.png
├── 03_walk_2.png
├── 04_attack.png
├── 05_cast.png
├── 06_hurt.png
├── spritesheet.png      # 384×64 horizontal strip (all 6 poses)
├── spritesheet_4x.png
├── spritesheet_8x.png
└── manifest.json        # Frame coords, labels, dimensions
```

## MCP Server

For integration with other AI agents via MCP (stdio transport):

```bash
python -m mithrandir.mcp_server
```

**Tools:**
- `prepare_sprite_prompts(character_description)` — SDXL prompts per pose
- `generate_sprites(character_description, ...)` — Local SDXL generation
- `build_transparent_sprites(character_description, ...)` — Post-processing
- `download_models(lightning_file)` — Pre-cache models

**MCP config:**
```json
{
  "mcpServers": {
    "mithrandir": {
      "command": "/Users/<you>/Projects/mithrandir/.venv/bin/python",
      "args": ["-m", "mithrandir.mcp_server"],
      "cwd": "/Users/<you>/Projects/mithrandir"
    }
  }
}
```

## Agent Skill (Antigravity)

The included skill (`.agent/skills/rpg-sprite-generator/SKILL.md`) enables:

```
User: "Generate sprites for a fire mage"
Agent: 1. mithrandir generate --prompt "..."
       2. mithrandir build --prompt "..."
       3. Reports output paths
```

## Style Specification

Style rules baked into every prompt:
- **Lineless pixel art** — no black outlines, contrast-based separation
- **~64×64 native grid** — chunky, game-ready pixels
- **Navy/black shadows** + **cyan/ice highlights**
- **Heroic proportions** — ~4.5–5 heads tall (NOT chibi)
- **3/4 dynamic view** — standard RPG perspective
- **White background (#FFFFFF)** — optimal for 1-bit alpha extraction
- **LoRA trigger word** `pixel art` prepended to every prompt

## Hardware Notes

| Hardware | Notes |
|----------|-------|
| Apple Silicon (M1/M2/M3/M4) | MPS backend, `float16` ✅ |
| NVIDIA GPU (CUDA) | Fastest, `float16` recommended |
| CPU only | Very slow (~10 min/image), use `float32` |

Memory: SDXL needs ~6–8 GB unified/GPU memory.
Use `--cpu-offload` if you have less.

## Requirements

- Python 3.11+
- macOS (Apple Silicon recommended) or Linux/Windows with CUDA
- Dependencies: see `pyproject.toml`
- **No API keys** — 100% local

## License

MIT
