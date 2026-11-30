# 🧙 Mithrandir

**Local pixel-art sprite generator & processor for macOS.**
Zero API keys. 100% offline post-processing. Agent-ready.

<p align="center">
  <img src="assets/reference_style.png" width="200" alt="Reference pixel-art style">
</p>

## Overview

Mithrandir takes AI-generated character images and transforms them into clean,
transparent pixel-art sprites ready for game engines. It handles:

- **Background removal** — Automatic solid-colour detection + flood-fill → 1-bit alpha
- **Pixel-grid alignment** — Downsample to native 64×64 grid, nearest-neighbour upscale
- **Multi-scale export** — 1×, 4×, 8× PNGs per pose
- **Spritesheet generation** — Horizontal strip + `manifest.json`

Designed to work with [Antigravity](https://antigravity.dev)'s native **Nano Banana**
image generator, but compatible with any source images.

## Quick Start

```bash
# Clone & setup
cd ~/Projects/mithrandir
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Generate prompts for a character
mithrandir prepare-prompts --prompt "Cyberpunk necromancer with rope and sword" --json

# (Generate images with Nano Banana or any tool, save to img/_raw/<slug>/)

# Build final transparent sprites
mithrandir build --prompt "Cyberpunk necromancer with rope and sword" --json
```

## Architecture

```
mithrandir/
├── assets/
│   └── reference_style.png      # Visual style reference for generation
├── img/
│   ├── _raw/                    # Temporary raw generated images (git-ignored)
│   └── <slug>/                  # Final processed sprites
│       ├── 01_idle.png          # 1× native (64×64)
│       ├── 01_idle_4x.png       # 4× upscaled (256×256)
│       ├── 01_idle_8x.png       # 8× upscaled (512×512)
│       ├── ...
│       ├── spritesheet.png      # Horizontal strip (all poses)
│       └── manifest.json        # Frame metadata
├── src/mithrandir/
│   ├── processor.py             # Image processing pipeline
│   ├── prompts.py               # Prompt templates & style rules
│   ├── cli.py                   # Typer CLI
│   └── mcp_server.py            # MCP server for agent integration
└── .agent/skills/
    └── rpg-sprite-generator/
        └── SKILL.md             # Antigravity agent skill
```

## CLI Reference

### `mithrandir prepare-prompts`

Generate optimised prompts for all standard RPG poses:

```bash
mithrandir prepare-prompts --prompt "Fire mage with staff" --json
```

**Poses:** `idle`, `walk_1`, `walk_2`, `attack`, `cast`, `hurt`

### `mithrandir build`

Process raw images into transparent sprites:

```bash
mithrandir build --prompt "Fire mage with staff" --json
```

Options:
| Flag | Default | Description |
|------|---------|-------------|
| `--native-size` | `64` | Native pixel grid size |
| `--tolerance` | `30` | Background colour detection tolerance |
| `--keep-raw` | `false` | Don't delete raw images after processing |
| `--input-dir` | `img/_raw/<slug>` | Custom raw images directory |
| `--output-dir` | `img/<slug>` | Custom output directory |

### `mithrandir info`

Show project paths:

```bash
mithrandir info
```

## MCP Server

For integration with other AI agents via MCP (stdio transport):

```bash
python -m mithrandir.mcp_server
```

**Tools exposed:**
- `prepare_sprite_prompts(character_description)` — Returns pose prompts as JSON
- `build_transparent_sprites(character_description, ...)` — Processes raw → transparent sprites

### MCP Configuration

Add to your MCP config:

```json
{
  "mcpServers": {
    "mithrandir": {
      "command": "python",
      "args": ["-m", "mithrandir.mcp_server"],
      "cwd": "~/Projects/mithrandir"
    }
  }
}
```

## Agent Skill

The included Antigravity skill (`.agent/skills/rpg-sprite-generator/SKILL.md`)
enables fully automatic sprite generation:

1. User describes a character
2. Agent runs `prepare-prompts` to get optimised prompts
3. Agent generates each pose with Nano Banana using `reference_style.png`
4. Agent runs `build` to produce final transparent sprites

## Style Specification

All prompts enforce these rules from the reference image:

- **Lineless pixel art** — No black outlines; contrast-based edge definition
- **~64×64 native grid** — Chunky, game-ready pixels
- **Deep navy/black shadows** with **cyan/ice highlights**
- **Heroic proportions** — ~4.5–5 heads tall (not chibi)
- **3/4 dynamic view** — Standard RPG perspective
- **White (#FFFFFF) background** — For clean alpha extraction

## Requirements

- Python 3.11+
- macOS (Apple Silicon recommended)
- Dependencies: `Pillow`, `numpy`, `typer`, `mcp`
- **No API keys required** — all processing is 100% local

## License

MIT
