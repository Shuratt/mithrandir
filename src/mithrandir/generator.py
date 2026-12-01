"""
Local image generator for Mithrandir.

Stack:
  - SDXL Base 1.0  (stabilityai/stable-diffusion-xl-base-1.0)
  - SDXL-Lightning LoRA  (ByteDance/SDXL-Lightning, 4-step or 8-step)
  - Pixel Art XL LoRA  (nerijs/pixel-art-xl  — SDXL-native, NOT SD 1.5)

The pipeline runs fully offline after the first model download.
Device priority: CUDA → MPS (Apple Silicon) → CPU.

Usage (programmatic):
    from mithrandir.generator import GeneratorConfig, generate_poses
    result = generate_poses("Cyberpunk necromancer", raw_dir, config)
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GeneratorConfig:
    """All tunables for the SDXL generation pipeline."""
    """All tunables for the SDXL generation pipeline."""

    # --- Models ---
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"

    # Lightning LoRA — ByteDance/SDXL-Lightning on HuggingFace
    lightning_lora_repo: str = "ByteDance/SDXL-Lightning"
    lightning_lora_file: str = "sdxl_lightning_4step_lora.safetensors"
    # Adapter weight: keep at 1.0 for Lightning (it replaces the scheduler, not blends)
    lightning_weight: float = 1.0

    # Pixel Art LoRA — SDXL-native (nerijs/pixel-art-xl on HuggingFace)
    pixel_lora_repo: str = "nerijs/pixel-art-xl"
    pixel_lora_file: str = "pixel-art-xl.safetensors"
    pixel_lora_trigger: str = "pixel art"  # trigger word for this LoRA
    pixel_weight: float = 0.72

    # --- Inference ---
    # Lightning 4-step MUST use guidance_scale=0 and 4 steps
    # Lightning 8-step MUST use guidance_scale=0 and 8 steps
    num_steps: int = 4         # 4 or 8 depending on lightning file chosen
    guidance_scale: float = 0.0  # Must be 0.0 for Lightning LoRA
    image_size: int = 1024     # SDXL native resolution

    # --- Hardware ---
    dtype_str: str = "float16"  # "float16" | "bfloat16" | "float32"
    # Set to True to offload model layers to CPU RAM (reduces VRAM/UMA usage)
    cpu_offload: bool = False
    # Set to True to use attention slicing (slower but lower memory)
    attention_slicing: bool = True
    # Seed for reproducibility; None = random
    seed: Optional[int] = 42

    # --- Cache ---
    # Where HuggingFace downloads models (default: ~/.cache/huggingface)
    hf_cache_dir: Optional[str] = None

    def replace(self, **kwargs) -> "GeneratorConfig":
        """Return a copy with overridden fields. Compatible with Python 3.11+."""
        import dataclasses
        return dataclasses.replace(self, **kwargs)


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def _get_device_and_dtype(config: GeneratorConfig):
    """Return (device_str, torch_dtype) based on available hardware."""
    import torch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(config.dtype_str, torch.float16)

    if torch.cuda.is_available():
        device = "cuda"
        logger.info("Using CUDA device")
    elif torch.backends.mps.is_available():
        device = "mps"
        logger.info("Using MPS device (Apple Silicon)")
        # MPS does not support float16 for all ops in older torch versions;
        # bfloat16 is safer but float16 works on torch >= 2.1
        if dtype == torch.float16:
            import torch as _t
            if _t.__version__ < "2.1":
                logger.warning("MPS: upgrading dtype to float32 for torch < 2.1")
                dtype = torch.float32
    else:
        device = "cpu"
        dtype = torch.float32
        logger.warning("No GPU detected — using CPU. Generation will be very slow.")

    return device, dtype


# ---------------------------------------------------------------------------
# Pipeline builder (lazy, cached at module level)
# ---------------------------------------------------------------------------

_pipeline_cache: dict = {}


def _build_pipeline(config: GeneratorConfig):
    """
    Build (or retrieve cached) SDXL + Lightning + Pixel Art pipeline.

    The pipeline is cached by (base_model_id, lightning_lora_file, pixel_lora_file)
    so repeated calls within the same process reuse the loaded weights.
    """
    import torch
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

    cache_key = (
        config.base_model_id,
        config.lightning_lora_file,
        config.pixel_lora_file,
    )
    if cache_key in _pipeline_cache:
        logger.info("Reusing cached pipeline")
        return _pipeline_cache[cache_key]

    device, dtype = _get_device_and_dtype(config)

    logger.info(f"Loading SDXL base: {config.base_model_id}")
    extra_kwargs = {}
    if config.hf_cache_dir:
        extra_kwargs["cache_dir"] = config.hf_cache_dir

    pipe = StableDiffusionXLPipeline.from_pretrained(
        config.base_model_id,
        torch_dtype=dtype,
        variant="fp16" if config.dtype_str == "float16" else None,
        use_safetensors=True,
        **extra_kwargs,
    )

    # --- Scheduler: EulerDiscrete with trailing timestep spacing (required for Lightning) ---
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
    )

    # --- Load Lightning LoRA ---
    logger.info(f"Loading Lightning LoRA: {config.lightning_lora_file}")
    pipe.load_lora_weights(
        config.lightning_lora_repo,
        weight_name=config.lightning_lora_file,
        adapter_name="lightning",
        **extra_kwargs,
    )

    # --- Load Pixel Art LoRA ---
    logger.info(f"Loading Pixel Art LoRA: {config.pixel_lora_file}")
    pipe.load_lora_weights(
        config.pixel_lora_repo,
        weight_name=config.pixel_lora_file,
        adapter_name="pixel_art",
        **extra_kwargs,
    )

    # --- Fuse LoRA adapters with their respective weights ---
    logger.info("Fusing LoRA adapters...")
    pipe.set_adapters(
        ["lightning", "pixel_art"],
        adapter_weights=[config.lightning_weight, config.pixel_weight],
    )
    pipe.fuse_lora()
    pipe.unload_lora_weights()

    # --- Memory optimisations ---
    if config.cpu_offload:
        logger.info("Enabling CPU offload...")
        pipe.enable_model_cpu_offload()
    else:
        logger.info(f"Moving pipeline to {device}...")
        pipe = pipe.to(device)

    if config.attention_slicing:
        pipe.enable_attention_slicing()

    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    _pipeline_cache[cache_key] = pipe
    logger.info("Pipeline ready")
    return pipe


# ---------------------------------------------------------------------------
# Single-image generation
# ---------------------------------------------------------------------------

def generate_image(
    prompt: str,
    output_path: Path,
    config: GeneratorConfig,
    negative_prompt: str = "",
) -> Path:
    """
    Generate a single image and save it as PNG to *output_path*.

    Returns the saved path.
    """
    import torch

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pipe = _build_pipeline(config)
    device, _ = _get_device_and_dtype(config)

    generator = None
    if config.seed is not None:
        generator = torch.Generator(device=device).manual_seed(config.seed)

    logger.info(f"Generating: {output_path.name}")
    logger.debug(f"  prompt: {prompt[:80]}…")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or _default_negative_prompt(),
        num_inference_steps=config.num_steps,
        guidance_scale=config.guidance_scale,
        width=config.image_size,
        height=config.image_size,
        generator=generator,
    )

    image = result.images[0]
    image.save(output_path, "PNG")
    logger.info(f"Saved → {output_path}")

    del result
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    return output_path


def _default_negative_prompt() -> str:
    return (
        "chibi, sprite sheet, multiple characters, crowd, grid, collage, "
        "blurry, anti-aliased, smooth gradients, dithering, noise, "
        "realistic photo, 3D render, watermark, text, ui, hud, "
        "black outline, border, frame, scenery, background objects"
    )


# ---------------------------------------------------------------------------
# Batch: generate all poses
# ---------------------------------------------------------------------------

def generate_poses(
    pose_prompts: list,  # list[PosePrompt] from prompts.py
    raw_dir: Path,
    config: Optional[GeneratorConfig] = None,
    negative_prompt: str = "",
    progress_callback=None,
) -> list[Path]:
    """
    Generate all poses into *raw_dir*.

    pose_prompts: list of PosePrompt objects from mithrandir.prompts.build_prompts()
    Returns list of saved file paths.
    """
    cfg = config or GeneratorConfig()
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for i, pp in enumerate(pose_prompts):
        out_path = raw_dir / f"{pp.file_prefix}.png"

        if out_path.exists():
            logger.info(f"Skipping existing: {out_path.name}")
            saved.append(out_path)
            continue

        # Prepend LoRA trigger word only if not already present
        if pp.prompt.lower().startswith(cfg.pixel_lora_trigger.lower()):
            full_prompt = pp.prompt
        else:
            full_prompt = f"{cfg.pixel_lora_trigger}, {pp.prompt}"

        # Keep the SAME seed across all poses for character consistency
        path = generate_image(
            prompt=full_prompt,
            output_path=out_path,
            config=cfg,
            negative_prompt=negative_prompt,
        )
        saved.append(path)

        if progress_callback:
            progress_callback(i + 1, len(pose_prompts), pp.pose_id)

    return saved


# ---------------------------------------------------------------------------
# Model download helper (pre-flight check)
# ---------------------------------------------------------------------------

def download_models(config: Optional[GeneratorConfig] = None) -> dict:
    """
    Pre-download all required models to the HF cache.
    Safe to call multiple times — HF skips already-cached files.
    Returns a summary dict.
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    cfg = config or GeneratorConfig()
    extra = {"cache_dir": cfg.hf_cache_dir} if cfg.hf_cache_dir else {}

    downloaded = []

    logger.info(f"Downloading SDXL base: {cfg.base_model_id}")
    snapshot_download(cfg.base_model_id, ignore_patterns=["*.ckpt"], **extra)
    downloaded.append(cfg.base_model_id)

    logger.info(f"Downloading Lightning LoRA: {cfg.lightning_lora_file}")
    hf_hub_download(
        repo_id=cfg.lightning_lora_repo,
        filename=cfg.lightning_lora_file,
        **extra,
    )
    downloaded.append(f"{cfg.lightning_lora_repo}/{cfg.lightning_lora_file}")

    logger.info(f"Downloading Pixel Art LoRA: {cfg.pixel_lora_file}")
    hf_hub_download(
        repo_id=cfg.pixel_lora_repo,
        filename=cfg.pixel_lora_file,
        **extra,
    )
    downloaded.append(f"{cfg.pixel_lora_repo}/{cfg.pixel_lora_file}")

    return {"status": "ok", "downloaded": downloaded}
