"""
Prompt templates for local SDXL + Pixel Art LoRA sprite generation.

Designed to stay strictly under CLIP's 77-token limit so that character
details and dramatic pose instructions are never truncated.

Encodes the visual style rules:
- Lineless pixel art, ~64×64 native grid
- Deep navy/black shadows, contrasted cyan/ice highlights
- Heroic tall proportions (solo single figure, isolated on white background)
- Dramatic, expressive action poses
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Pose definitions — dramatic, expressive, visually distinct silhouettes
# ---------------------------------------------------------------------------

POSES: dict[str, str] = {
    "idle": "calm ready stance, weight balanced, weapon held low at side, looking forward",
    "walk_1": "dynamic striding walk, left leg stepped far forward, right arm swinging back, cloak flowing",
    "walk_2": "dynamic striding walk, right leg stepped far forward, left arm swinging back, leaning slightly forward",
    "attack": "fierce lunging slash pose, body twisted forward, weapon swinging wide in a dramatic arc",
    "cast": "dramatic spellcasting pose, leaning back with both arms raised high, glowing cyan energy vortex in hands",
    "hurt": "dramatic recoiling hurt pose, knocked backward off balance, torso arched back, one arm raised defensively",
}

# ---------------------------------------------------------------------------
# Compact style tags (under 77 CLIP tokens total with character + pose)
# Avoid negative phrasing ("NOT chibi", "NO outlines") in positive prompts!
# ---------------------------------------------------------------------------

STYLE_PREFIX = "pixel art, solo, single tall heroic adult figure, full body centered, three-quarter view,"
STYLE_SUFFIX = "lineless pixel art, deep navy shadows, cyan highlights, isolated on plain solid white background"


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
    Build concise (<77 tokens) SDXL prompts for all standard poses.

    Character description and pose come early so CLIP never truncates them.
    """
    results: list[PosePrompt] = []
    for i, (pose_id, pose_desc) in enumerate(POSES.items(), 1):
        prefix = f"{i:02d}_{pose_id}"
        prompt = (
            f"{STYLE_PREFIX} "
            f"{character_description}, "
            f"{pose_desc}, "
            f"{STYLE_SUFFIX}"
        )
        results.append(PosePrompt(
            pose_id=pose_id,
            label=pose_id,
            file_prefix=prefix,
            prompt=prompt,
        ))
    return results
