"""
app.py
------
Main Streamlit application for the Multilingual Image Caption Generator.

Pipeline:
    1. User uploads an image.
    2. A pretrained BLIP model generates an English caption.
    3. The caption is translated into a user-selected Indian language
       using a pretrained NLLB-200 model.
    4. The translated caption is converted to speech (gTTS) — playable
       and downloadable.
    5. A PDF report (image + captions + timestamp) can be exported.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from caption_generator import CaptionGenerator
from pdf_export import generate_pdf_report
from speech import generate_speech
from translator import SUPPORTED_LANGUAGES, Translator
from utils import cleanup_old_outputs, ensure_directories, get_logger, get_output_path

logger = get_logger(__name__)

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Multilingual Image Caption Generator",
    page_icon="🖼️",
    layout="centered",
    initial_sidebar_state="expanded",
)

ensure_directories()
cleanup_old_outputs(max_files=50)


# --------------------------------------------------------------------------
# Cached model loaders
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_caption_generator() -> CaptionGenerator:
    """Load and cache the BLIP captioning model across reruns/sessions."""
    return CaptionGenerator()


@st.cache_resource(show_spinner=False)
def load_translator() -> Translator:
    """Load and cache the NLLB translation model across reruns/sessions."""
    return Translator()


# --------------------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize all session state keys used by the app, if not already set."""
    defaults = {
        "uploaded_image_path": None,
        "english_caption": None,
        "translated_caption": None,
        "selected_language": "Hindi",
        "audio_path": None,
        "pdf_path": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# --------------------------------------------------------------------------
# Custom styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.1rem;
            font-weight: 700;
            color: #1F2937;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            font-size: 1rem;
            color: #6B7280;
            margin-bottom: 1.5rem;
        }
        .section-header {
            font-size: 1.15rem;
            font-weight: 600;
            color: #374151;
            border-bottom: 2px solid #E5E7EB;
            padding-bottom: 0.3rem;
            margin-top: 1.6rem;
            margin-bottom: 0.8rem;
        }
        .caption-box {
            background-color: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            font-size: 1.02rem;
            color: #111827;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app generates an English caption for your image using the "
        "pretrained **BLIP** model, translates it into an Indian language "
        "with **NLLB-200**, converts it to speech, and lets you export "
        "everything as a PDF."
    )
    st.markdown("**Models used:**")
    st.markdown(
        "- Captioning: `Salesforce/blip-image-captioning-base`\n"
        "- Translation: `facebook/nllb-200-distilled-600M`\n"
        "- Speech: `gTTS`"
    )
    st.markdown("---")
    st.markdown("**Supported languages:**")
    st.markdown(", ".join(SUPPORTED_LANGUAGES.keys()))


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<div class="main-title">🖼️ Multilingual Image Caption Generator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload an image, get an AI-generated caption, translate it into '
    'Indian languages, listen to it, and export a PDF report.</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# 1. Upload section
# --------------------------------------------------------------------------
st.markdown('<div class="section-header">📤 Upload Image</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image file (JPG, JPEG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload a clear photo for the best captioning results.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image.load()  # Force-validate the file is a real image.

        # Persist the uploaded image to disk so it can be reused for the PDF export.
        image_path = get_output_path(prefix="uploaded_image", extension="png")
        image.convert("RGB").save(image_path, format="PNG")
        st.session_state["uploaded_image_path"] = str(image_path)

        st.image(image, caption="Image Preview", use_container_width=True)

        # Reset downstream results whenever a new image is uploaded.
        if st.session_state.get("_last_uploaded_name") != uploaded_file.name:
            st.session_state["english_caption"] = None
            st.session_state["translated_caption"] = None
            st.session_state["audio_path"] = None
            st.session_state["pdf_path"] = None
            st.session_state["_last_uploaded_name"] = uploaded_file.name

    except UnidentifiedImageError:
        st.error("The uploaded file could not be read as a valid image. Please try a different file.")
        logger.warning("UnidentifiedImageError for file: %s", uploaded_file.name)
    except Exception as exc:  # noqa: BLE001
        st.error(f"An unexpected error occurred while loading the image: {exc}")
        logger.exception("Unexpected error while loading uploaded image.")


# --------------------------------------------------------------------------
# 2. Caption generation section
# --------------------------------------------------------------------------
if st.session_state["uploaded_image_path"]:
    st.markdown('<div class="section-header">📝 Generate Caption</div>', unsafe_allow_html=True)

    if st.button("✨ Generate English Caption", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading captioning model and analyzing image..."):
                generator = load_caption_generator()
                img = Image.open(st.session_state["uploaded_image_path"])
                result = generator.generate_caption(img)
                st.session_state["english_caption"] = result.caption
                # Reset downstream results since the caption changed.
                st.session_state["translated_caption"] = None
                st.session_state["audio_path"] = None
                st.session_state["pdf_path"] = None
        except ValueError as ve:
            st.error(f"Invalid input: {ve}")
        except RuntimeError as re:
            st.error(f"Captioning failed: {re}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"An unexpected error occurred: {exc}")
            logger.exception("Unexpected error during caption generation.")

    if st.session_state["english_caption"]:
        st.markdown(
            f'<div class="caption-box">🇬🇧 <b>English Caption:</b><br>{st.session_state["english_caption"]}</div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# 3. Translation section
# --------------------------------------------------------------------------
if st.session_state["english_caption"]:
    st.markdown('<div class="section-header">🌐 Translate Caption</div>', unsafe_allow_html=True)

    language_options = [lang for lang in SUPPORTED_LANGUAGES if lang != "English"]
    selected_language = st.selectbox(
        "Select target language",
        options=language_options,
        index=language_options.index(st.session_state["selected_language"])
        if st.session_state["selected_language"] in language_options
        else 0,
    )
    st.session_state["selected_language"] = selected_language

    if st.button("🌍 Translate Caption", type="primary", use_container_width=True):
        try:
            with st.spinner(f"Loading translation model and translating to {selected_language}..."):
                translator = load_translator()
                result = translator.translate(
                    text=st.session_state["english_caption"],
                    target_language=selected_language,
                )
                st.session_state["translated_caption"] = result.translated_text
                # Reset downstream results since the translation changed.
                st.session_state["audio_path"] = None
                st.session_state["pdf_path"] = None
        except ValueError as ve:
            st.error(f"Invalid input: {ve}")
        except RuntimeError as re:
            st.error(f"Translation failed: {re}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"An unexpected error occurred: {exc}")
            logger.exception("Unexpected error during translation.")

    if st.session_state["translated_caption"]:
        st.markdown(
            f'<div class="caption-box">🌏 <b>{st.session_state["selected_language"]} Caption:</b><br>'
            f'{st.session_state["translated_caption"]}</div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# 4. Text-to-speech section
# --------------------------------------------------------------------------
if st.session_state["translated_caption"]:
    st.markdown('<div class="section-header">🔊 Listen to Translation</div>', unsafe_allow_html=True)

    if st.button("🎙️ Generate Audio", type="primary", use_container_width=True):
        try:
            with st.spinner("Synthesizing speech..."):
                lang_code = Translator.get_gtts_code(st.session_state["selected_language"])
                speech_result = generate_speech(
                    text=st.session_state["translated_caption"],
                    language_code=lang_code,
                )
                st.session_state["audio_path"] = str(speech_result.audio_path)
        except ValueError as ve:
            st.error(f"Invalid input: {ve}")
        except RuntimeError as re:
            st.error(f"Speech generation failed: {re}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"An unexpected error occurred: {exc}")
            logger.exception("Unexpected error during speech generation.")

    if st.session_state["audio_path"] and Path(st.session_state["audio_path"]).exists():
        audio_bytes = Path(st.session_state["audio_path"]).read_bytes()
        st.audio(audio_bytes, format="audio/mp3")
        st.download_button(
            label="⬇️ Download Audio (MP3)",
            data=audio_bytes,
            file_name=f"caption_audio_{st.session_state['selected_language'].lower()}.mp3",
            mime="audio/mpeg",
            use_container_width=True,
        )


# --------------------------------------------------------------------------
# 5. PDF export section
# --------------------------------------------------------------------------
if st.session_state["translated_caption"]:
    st.markdown('<div class="section-header">📄 Export PDF Report</div>', unsafe_allow_html=True)

    if st.button("📑 Generate PDF Report", type="primary", use_container_width=True):
        try:
            with st.spinner("Building PDF report..."):
                pdf_result = generate_pdf_report(
                    image_path=Path(st.session_state["uploaded_image_path"]),
                    english_caption=st.session_state["english_caption"],
                    translated_caption=st.session_state["translated_caption"],
                    target_language=st.session_state["selected_language"],
                )
                st.session_state["pdf_path"] = str(pdf_result.pdf_path)
        except ValueError as ve:
            st.error(f"Invalid input: {ve}")
        except RuntimeError as re:
            st.error(f"PDF generation failed: {re}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"An unexpected error occurred: {exc}")
            logger.exception("Unexpected error during PDF generation.")

    if st.session_state["pdf_path"] and Path(st.session_state["pdf_path"]).exists():
        pdf_bytes = Path(st.session_state["pdf_path"]).read_bytes()
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name="image_caption_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Built with Streamlit, PyTorch, and Hugging Face Transformers. "
    "Models: BLIP (image captioning) · NLLB-200 (translation) · gTTS (speech)."
)
