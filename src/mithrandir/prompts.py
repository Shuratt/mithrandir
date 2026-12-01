"""
Prompt templates for local SDXL + Pixel Art LoRA sprite generation.

Designed to stay strictly under CLIP's 77-token limit so that character
details and dramatic pose instructions are never truncated.

Key prompt engineering rules for SDXL + pixel-art-xl:
- Put the character description FIRST (right after "pixel art, solo,") so
  secondary items like "parrot", "pistol", "rope" get maximum attention.
- Never use the word "walk" in walk frames (it triggers multi-frame sprite
  sheets around the character); describe the leg/arm stride directly.
- Avoid "vortex" or background-altering effects so background stays solid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Pose definitions — dramatic, expressive, visually distinct silhouettes
# ---------------------------------------------------------------------------

POSES: dict[str, str] = {
    "idle": "calm ready stance, standing tall, balanced weight, looking forward",
    "walk_1": "stepping forward, left leg extended far ahead, right arm swinging back",
    "walk_2": "stepping forward, right leg extended far ahead, left arm swinging back",
    "attack": "fierce lunging action pose, torso twisted forward, striking wide",
    "cast": "dramatic power stance, leaning back, both arms raised high with glowing cyan sparks",
    "hurt": "recoiling backward off balance, torso arched back, one arm raised defensively",
}

# ---------------------------------------------------------------------------
# Compact style tags (under 77 CLIP tokens total with character + pose)
# ---------------------------------------------------------------------------

STYLE_PREFIX = "pixel art, solo, single full-body tall character,"
STYLE_SUFFIX = "three-quarter view, lineless pixel art, navy shadows, cyan highlights, plain solid white background"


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

    Places character_description immediately after the trigger so all
    accessories (e.g. parrot, pistol, rope, sword) are rendered faithfully.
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
