"""
caption_generator.py
---------------------
Generates English captions for images using the pretrained Salesforce BLIP
image-captioning model (Salesforce/blip-image-captioning-base) from
Hugging Face Transformers.

No training, fine-tuning, or dataset download is required. The model
weights are downloaded automatically by `transformers` on first use and
cached locally (see the `models/` directory / HF cache).

Design notes:
    - The model and processor are loaded once and reused (see `load_model`
      and how it is cached via `st.cache_resource` in app.py).
    - This module has no Streamlit dependency itself, so it can be reused
      or unit-tested independently of the UI layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from utils import get_logger

logger = get_logger(__name__)

# Pretrained BLIP checkpoint — state-of-the-art, ready-to-use captioning model.
MODEL_NAME: str = "Salesforce/blip-image-captioning-base"


@dataclass
class CaptionResult:
    """Simple container for a captioning result."""

    caption: str
    model_name: str


class CaptionGenerator:
    """Wraps the pretrained BLIP model for image captioning.

    Usage:
        generator = CaptionGenerator()
        result = generator.generate_caption(pil_image)
        print(result.caption)
    """

    def __init__(self, device: Optional[str] = None) -> None:
        """Load the BLIP processor and model.

        Args:
            device: Torch device string ("cuda" or "cpu"). If None,
                the best available device is selected automatically.

        Raises:
            RuntimeError: If the model or processor fail to load.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading BLIP captioning model '%s' on device '%s'...", MODEL_NAME, self.device)

        try:
            self.processor = BlipProcessor.from_pretrained(MODEL_NAME)
            self.model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
            self.model.to(self.device)
            self.model.eval()
            logger.info("BLIP model loaded successfully.")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load BLIP model.")
            raise RuntimeError(
                "Could not load the image captioning model. "
                "Please check your internet connection and try again."
            ) from exc

    @torch.no_grad()
    def generate_caption(
        self,
        image: Image.Image,
        max_new_tokens: int = 50,
        num_beams: int = 4,
    ) -> CaptionResult:
        """Generate an English caption for the given image.

        Args:
            image: A PIL Image (any mode; will be converted to RGB).
            max_new_tokens: Maximum number of tokens to generate.
            num_beams: Beam search width for higher quality captions.

        Returns:
            A ``CaptionResult`` containing the generated caption text.

        Raises:
            ValueError: If the provided image is invalid or empty.
            RuntimeError: If caption generation fails unexpectedly.
        """
        if image is None:
            raise ValueError("No image provided for captioning.")

        try:
            rgb_image = image.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise ValueError("The uploaded file could not be read as a valid image.") from exc

        try:
            inputs = self.processor(images=rgb_image, return_tensors="pt").to(self.device)
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
            caption_text = self.processor.decode(output_ids[0], skip_special_tokens=True)
            caption_text = caption_text.strip().capitalize()

            if not caption_text:
                raise RuntimeError("The model returned an empty caption.")

            logger.info("Generated caption: %s", caption_text)
            return CaptionResult(caption=caption_text, model_name=MODEL_NAME)

        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Caption generation failed.")
            raise RuntimeError("Failed to generate a caption for this image. Please try another image.") from exc
