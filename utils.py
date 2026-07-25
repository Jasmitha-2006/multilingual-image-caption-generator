"""
utils.py
--------
Shared utility functions for the Multilingual Image Caption Generator.

Responsibilities:
    - Centralized logging configuration
    - Filesystem helpers (directory creation, unique filenames)
    - Small, reusable helper functions used across modules

No model logic lives here — this module is deliberately dependency-light
so it can be imported safely by every other module without circular
imports or heavy startup costs.
"""

from __future__ import annotations

import logging
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Project-wide paths
# --------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
MODELS_DIR: Path = BASE_DIR / "models"


def ensure_directories() -> None:
    """Create the assets/, outputs/, and models/ directories if missing.

    This is called once at application startup so that every downstream
    module can safely assume these directories exist.
    """
    for directory in (ASSETS_DIR, OUTPUTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger instance.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A ``logging.Logger`` with a consistent format across the app.
        Handlers are only attached once to avoid duplicate log lines
        when Streamlit re-runs the script.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger


def generate_unique_filename(prefix: str, extension: str) -> str:
    """Generate a unique, collision-safe filename.

    Args:
        prefix: A short prefix describing the file (e.g. "caption_audio").
        extension: File extension WITHOUT the leading dot (e.g. "mp3").

    Returns:
        A filename string such as ``caption_audio_20260720_101530_ab12cd.mp3``.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid.uuid4().hex[:6]
    return f"{prefix}_{timestamp}_{short_uuid}.{extension}"


def get_output_path(prefix: str, extension: str) -> Path:
    """Build a full path inside OUTPUTS_DIR for a new generated file.

    Args:
        prefix: Short descriptive prefix for the file name.
        extension: File extension without the leading dot.

    Returns:
        Absolute ``Path`` to the (not-yet-created) output file.
    """
    ensure_directories()
    filename = generate_unique_filename(prefix, extension)
    return OUTPUTS_DIR / filename


def current_timestamp_str() -> str:
    """Return a human-readable timestamp string for display/PDF use."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def cleanup_old_outputs(max_files: int = 50) -> None:
    """Keep the outputs/ directory from growing unbounded.

    Deletes the oldest files once the number of files exceeds ``max_files``.
    This is a lightweight, best-effort cleanup — failures are logged but
    never raised, since this is not critical to app functionality.

    Args:
        max_files: Maximum number of files to retain in OUTPUTS_DIR.
    """
    logger = get_logger(__name__)
    try:
        ensure_directories()
        files = [f for f in OUTPUTS_DIR.iterdir() if f.is_file() and f.name != ".gitkeep"]
        if len(files) <= max_files:
            return
        files.sort(key=lambda f: f.stat().st_mtime)
        excess = len(files) - max_files
        for f in files[:excess]:
            os.remove(f)
            logger.info("Removed old output file: %s", f.name)
    except Exception as exc:  # noqa: BLE001 - best-effort cleanup
        logger.warning("Cleanup of old outputs failed: %s", exc)
