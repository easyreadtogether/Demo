"""
Icon generation using Stable Diffusion + ETH Zurich EasyRead LoRA.

The LoRA weights are loaded from a HuggingFace Hub repository configured
via the ICON_LORA_REPO environment variable.  If no repo is set the base
model is used without adaptation (useful for testing).

To publish the ETH weights:
    huggingface-cli upload <your-org>/eth-easyread-lora ./backend/weights/
Then set:
    ICON_LORA_REPO=<your-org>/eth-easyread-lora
"""

import io
import logging
import torch
from pathlib import Path
from typing import Optional
from PIL import Image
from services.config import Config

logger = logging.getLogger(__name__)


class IconGenerator:
    DEFAULT_NEGATIVE = "blurry, photo, photograph, realistic, complex, detailed background"

    def __init__(self):
        self.config = Config()
        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps"  if torch.backends.mps.is_available()
            else "cpu"
        )
        logger.info("Loading icon generation pipeline on %s", self.device)
        self._load_pipeline()

    def _load_pipeline(self):
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.pipeline = StableDiffusionPipeline.from_pretrained(
            self.config.ICON_BASE_MODEL,
            torch_dtype=dtype,
            safety_checker=None,
        )
        self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipeline.scheduler.config
        )

        # Load ETH LoRA weights from HF Hub when configured
        if self.config.ICON_LORA_REPO:
            logger.info("Loading ETH LoRA weights from HF Hub: %s", self.config.ICON_LORA_REPO)
            try:
                from peft import PeftModel
                self.pipeline.unet = PeftModel.from_pretrained(
                    self.pipeline.unet,
                    self.config.ICON_LORA_REPO,
                )
                logger.info("ETH LoRA weights loaded.")
            except Exception as e:
                logger.error("Failed to load LoRA weights: %s — using base model.", e)
        else:
            logger.warning(
                "ICON_LORA_REPO not set — generating with base SD model. "
                "Upload backend/weights/ to HF Hub and set ICON_LORA_REPO."
            )

        self.pipeline = self.pipeline.to(self.device)
        self.pipeline.enable_attention_slicing()
        logger.info("Icon generation pipeline ready.")

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        size: int = 256,
        seed: Optional[int] = None,
        background_color: Optional[str] = None,
        skin_color: Optional[str] = None,
        hair_color: Optional[str] = None,
    ) -> Image.Image:
        # Prepend instance token if LoRA is loaded
        trigger = self.config.ICON_LORA_TRIGGER
        full_prompt = f"{trigger} {prompt}" if trigger and self.config.ICON_LORA_REPO else prompt

        extras = []
        if background_color: extras.append(f"background color: {background_color}")
        if skin_color:        extras.append(f"skin color: {skin_color}")
        if hair_color:        extras.append(f"hair color: {hair_color}")
        if extras:
            full_prompt = f"{full_prompt}; {'; '.join(extras)}"

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        with torch.inference_mode():
            result = self.pipeline(
                prompt=full_prompt,
                negative_prompt=negative_prompt or self.DEFAULT_NEGATIVE,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=size,
                width=size,
                generator=generator,
            )
        return result.images[0]

    def generate_to_bytes(self, prompt: str, **kwargs) -> bytes:
        image = self.generate(prompt, **kwargs)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()
