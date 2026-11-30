"""
Prompt templates for Nano Banana image generation.

Encodes the visual style rules derived from the reference image:
- Lineless pixel art, ~64×64 native grid
- Deep shadow (navy/black), contrasted highlights (cyan/ice)
- Heroic proportions (~4.5–5 heads tall), 3/4 dynamic pose
- Solid uniform background for clean alpha extraction
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Pose definitions
# ---------------------------------------------------------------------------

POSES: dict[str, str] = {
    "idle": "standing idle pose, weight on one leg, relaxed but alert, weapon held at side",
    "walk_1": "mid-stride walk cycle frame 1, left foot forward, arms swinging naturally",
    "walk_2": "mid-stride walk cycle frame 2, right foot forward, arms swinging naturally",
    "attack": "dynamic attack pose, weapon swinging forward with momentum, weight shifted",
    "cast": "spell-casting pose, one hand raised with magical energy gathering, dramatic stance",
    "hurt": "recoiling hurt pose, body leaning back, one arm raised defensively, pained expression",
}

# ---------------------------------------------------------------------------
# Style prefix — baked-in from reference_style.png analysis
# ---------------------------------------------------------------------------

STYLE_PREFIX = (
    "Pixel art character sprite, lineless pixel art style with NO black outlines, "
    "high-readability chunky pixels on a visible grid (~64x64 native resolution), "
    "deep navy-blue and black shadows, contrasted cyan and ice-white highlights, "
    "heroic proportions approximately 4.5 to 5 heads tall (NOT chibi), "
    "three-quarter view dynamic pose, single character fully visible, "
    "clean flat shading with NO anti-aliasing NO gradients NO dithering, "
)

BG_SUFFIX = "on a plain solid pure white #FFFFFF background, no ground shadow, no scenery, no other objects."


# ---------------------------------------------------------------------------
# Slug helper
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    """Convert prompt text to a filesystem-safe slug."""
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PosePrompt:
    """A single pose's generation prompt + metadata."""
    pose_id: str
    label: str
    file_prefix: str
    prompt: str


def build_prompts(character_description: str) -> list[PosePrompt]:
    """
    Build optimised Nano Banana prompts for all standard poses.

    Returns a list of PosePrompt with the full prompt string ready to use.
    """
    results: list[PosePrompt] = []
    for i, (pose_id, pose_desc) in enumerate(POSES.items(), 1):
        prefix = f"{i:02d}_{pose_id}"
        prompt = (
            f"{STYLE_PREFIX}"
            f"{character_description}, {pose_desc}, "
            f"{BG_SUFFIX}"
        )
        results.append(PosePrompt(
            pose_id=pose_id,
            label=pose_id,
            file_prefix=prefix,
            prompt=prompt,
        ))
    return results
