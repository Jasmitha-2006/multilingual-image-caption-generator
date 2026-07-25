"""
speech.py
---------
Converts translated caption text into speech audio using gTTS
(Google Text-to-Speech). Produces MP3 files saved to the outputs/
directory, ready for playback and download in the Streamlit UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gtts import gTTS
from gtts.tts import gTTSError

from utils import get_logger, get_output_path

logger = get_logger(__name__)

# gTTS language codes we support (kept in sync with translator.NLLB_TO_GTTS_LANG).
SUPPORTED_GTTS_LANGUAGES = {"en", "hi", "te", "ta", "kn", "ml"}


@dataclass
class SpeechResult:
    """Simple container for a text-to-speech result."""

    audio_path: Path
    language_code: str
    text: str


def generate_speech(text: str, language_code: str) -> SpeechResult:
    """Generate an MP3 audio file for the given text and language.

    Args:
        text: The text to convert to speech (already translated).
        language_code: A gTTS-compatible language code (e.g. "hi", "en").

    Returns:
        A ``SpeechResult`` containing the path to the generated MP3 file.

    Raises:
        ValueError: If the text is empty or the language is unsupported.
        RuntimeError: If speech synthesis fails (e.g. network issue).
    """
    if not text or not text.strip():
        raise ValueError("No text provided for speech synthesis.")

    if language_code not in SUPPORTED_GTTS_LANGUAGES:
        raise ValueError(
            f"Unsupported language code for speech synthesis: '{language_code}'. "
            f"Supported codes: {sorted(SUPPORTED_GTTS_LANGUAGES)}"
        )

    output_path = get_output_path(prefix=f"caption_audio_{language_code}", extension="mp3")

    try:
        logger.info("Generating speech audio (lang=%s) -> %s", language_code, output_path.name)
        tts = gTTS(text=text, lang=language_code)
        tts.save(str(output_path))
        logger.info("Speech audio saved successfully.")
        return SpeechResult(audio_path=output_path, language_code=language_code, text=text)

    except gTTSError as exc:
        logger.exception("gTTS service error during speech synthesis.")
        raise RuntimeError(
            "Text-to-speech service is currently unavailable. "
            "Please check your internet connection and try again."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during speech synthesis.")
        raise RuntimeError("Failed to generate audio for the caption.") from exc
