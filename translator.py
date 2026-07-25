"""
translator.py
--------------
Translates English text into supported Indian languages using Meta's
pretrained NLLB (No Language Left Behind) model from Hugging Face
Transformers.

Why NLLB instead of MarianMT?
    MarianMT (Helsinki-NLP/opus-mt-*) does not provide reliable, officially
    supported checkpoints for English -> Telugu / Kannada / Malayalam.
    NLLB-200 is a single pretrained multilingual model that natively
    supports all required Indian languages with strong translation
    quality, avoiding the need to load five separate MarianMT models.

No training or fine-tuning is performed — the model is used purely for
inference via `model.generate()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from utils import get_logger

logger = get_logger(__name__)

# Pretrained multilingual translation checkpoint (distilled, CPU-friendly).
MODEL_NAME: str = "facebook/nllb-200-distilled-600M"

# Human-readable language name -> NLLB FLORES-200 language code.
SUPPORTED_LANGUAGES: Dict[str, str] = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Telugu": "tel_Telu",
    "Tamil": "tam_Taml",
    "Kannada": "kan_Knda",
    "Malayalam": "mal_Mlym",
}

# NLLB language code -> gTTS language code (used by speech.py).
NLLB_TO_GTTS_LANG: Dict[str, str] = {
    "eng_Latn": "en",
    "hin_Deva": "hi",
    "tel_Telu": "te",
    "tam_Taml": "ta",
    "kan_Knda": "kn",
    "mal_Mlym": "ml",
}


@dataclass
class TranslationResult:
    """Simple container for a translation result."""

    original_text: str
    translated_text: str
    target_language: str


class Translator:
    """Wraps the pretrained NLLB model for English -> Indian language translation.

    Usage:
        translator = Translator()
        result = translator.translate("A dog running on the beach.", "Hindi")
        print(result.translated_text)
    """

    def __init__(self, device: Optional[str] = None) -> None:
        """Load the NLLB tokenizer and model.

        Args:
            device: Torch device string ("cuda" or "cpu"). If None,
                the best available device is selected automatically.

        Raises:
            RuntimeError: If the model or tokenizer fail to load.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading translation model '%s' on device '%s'...", MODEL_NAME, self.device)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Translation model loaded successfully.")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load translation model.")
            raise RuntimeError(
                "Could not load the translation model. "
                "Please check your internet connection and try again."
            ) from exc

    @torch.no_grad()
    def translate(
        self,
        text: str,
        target_language: str,
        source_language: str = "English",
        max_new_tokens: int = 100,
    ) -> TranslationResult:
        """Translate text into the given target language.

        Args:
            text: The English source text to translate.
            target_language: One of the keys in ``SUPPORTED_LANGUAGES``.
            source_language: Source language name (defaults to "English").
            max_new_tokens: Maximum number of tokens to generate.

        Returns:
            A ``TranslationResult`` with the translated text.

        Raises:
            ValueError: If the text is empty or the language is unsupported.
            RuntimeError: If translation fails unexpectedly.
        """
        if not text or not text.strip():
            raise ValueError("No text provided for translation.")

        if target_language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported target language: '{target_language}'. "
                f"Supported languages: {list(SUPPORTED_LANGUAGES.keys())}"
            )
        if source_language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported source language: '{source_language}'.")

        # If the target is English itself, no translation is needed.
        if target_language == "English":
            return TranslationResult(
                original_text=text,
                translated_text=text,
                target_language=target_language,
            )

        src_code = SUPPORTED_LANGUAGES[source_language]
        tgt_code = SUPPORTED_LANGUAGES[target_language]

        try:
            self.tokenizer.src_lang = src_code
            encoded = self.tokenizer(text, return_tensors="pt").to(self.device)

            forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_code)
            generated_tokens = self.model.generate(
                **encoded,
                forced_bos_token_id=forced_bos_token_id,
                max_new_tokens=max_new_tokens,
            )
            translated_text = self.tokenizer.batch_decode(
                generated_tokens, skip_special_tokens=True
            )[0].strip()

            if not translated_text:
                raise RuntimeError("The translation model returned empty text.")

            logger.info("Translated to %s: %s", target_language, translated_text)
            return TranslationResult(
                original_text=text,
                translated_text=translated_text,
                target_language=target_language,
            )

        except (ValueError, RuntimeError):
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Translation failed.")
            raise RuntimeError(
                f"Failed to translate the caption into {target_language}. Please try again."
            ) from exc

    @staticmethod
    def get_gtts_code(target_language: str) -> str:
        """Map a supported language name to its gTTS language code.

        Args:
            target_language: One of the keys in ``SUPPORTED_LANGUAGES``.

        Returns:
            The gTTS-compatible language code (e.g. "hi" for Hindi).

        Raises:
            ValueError: If the language is unsupported.
        """
        if target_language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: '{target_language}'.")
        nllb_code = SUPPORTED_LANGUAGES[target_language]
        return NLLB_TO_GTTS_LANG[nllb_code]
