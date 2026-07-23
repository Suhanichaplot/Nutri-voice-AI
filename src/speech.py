"""Voice capture and transcription via faster-whisper.

Transcribes audio to native script (no auto-translation to English).
Language is auto-detected. Supports all faster-whisper audio formats via ffmpeg.
"""

import tempfile
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from faster_whisper import WhisperModel

import config
from src.schema import TranscriptResult

logger = logging.getLogger(__name__)

# Module-level cache for the loaded model
_model: Optional[WhisperModel] = None


def load_whisper_model() -> WhisperModel:
    """
    Load and cache the faster-whisper model.

    Returns a WhisperModel instance. Subsequent calls return the cached model.
    Uses config.WHISPER_MODEL_SIZE, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE.
    """
    global _model
    if _model is not None:
        return _model

    logger.info(
        "Loading faster-whisper model: size=%s, device=%s, compute=%s",
        config.WHISPER_MODEL_SIZE,
        config.WHISPER_DEVICE,
        config.WHISPER_COMPUTE_TYPE,
    )
    _model = WhisperModel(
        config.WHISPER_MODEL_SIZE,
        device=config.WHISPER_DEVICE,
        compute_type=config.WHISPER_COMPUTE_TYPE,
    )
    logger.info("Whisper model loaded successfully.")
    return _model


def transcribe_audio(audio_path: Path) -> TranscriptResult:
    """
    Transcribe an audio file to text in the native spoken script.

    - Uses faster-whisper with language auto-detection.
    - Does NOT translate to English (task="transcribe").
    - Returns TranscriptResult with raw_text, detected language, confidence.

    Args:
        audio_path: Path to the audio file. Any format ffmpeg supports.

    Returns:
        TranscriptResult with transcript in native script.

    Raises:
        FileNotFoundError: If audio_path does not exist.
        RuntimeError: If transcription fails.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = load_whisper_model()

    try:
        segments, info = model.transcribe(
            str(audio_path),
            task="transcribe",       # transcribe, NOT translate
            beam_size=5,
            vad_filter=True,         # filter out silence
        )

        # Materialize segments (generator) into full text
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text)

        raw_text = "".join(text_parts).strip()

        return TranscriptResult(
            raw_text=raw_text,
            language=info.language,
            language_confidence=round(info.language_probability, 4),
            audio_duration_s=round(info.duration, 2),
        )

    except Exception as e:
        logger.error("Transcription failed for %s: %s", audio_path, e)
        raise RuntimeError(f"Transcription failed: {e}") from e


def transcribe_bytes(audio_bytes: bytes, suffix: str = ".wav") -> TranscriptResult:
    """
    Convenience wrapper: writes bytes to a temp file, calls transcribe_audio.

    Used by Streamlit's st.audio_input() which returns bytes.

    Args:
        audio_bytes: Raw audio data.
        suffix: File extension for the temp file (e.g. ".wav", ".webm").

    Returns:
        TranscriptResult with transcript in native script.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    try:
        return transcribe_audio(tmp_path)
    finally:
        # Clean up temp file
        try:
            tmp_path.unlink()
        except OSError:
            pass


def log_transcript(raw: str, corrected: str, language: str) -> None:
    """
    Append a raw vs corrected transcript pair to the local log file.

    Format: timestamp \\t language \\t raw \\t corrected
    Log file path is config.TRANSCRIPT_LOG.

    Args:
        raw: Original uncorrected transcript.
        corrected: User-corrected transcript (same as raw if no edits).
        language: Detected ISO 639-1 language code.
    """
    try:
        log_path = config.TRANSCRIPT_LOG
        # Create file with header if it doesn't exist
        if not log_path.exists():
            log_path.write_text("timestamp\tlanguage\traw\tcorrected\n", encoding="utf-8")

        timestamp = datetime.now().isoformat()
        with open(log_path, "a", encoding="utf-8") as f:
            # Escape tabs/newlines in transcript text
            raw_clean = raw.replace("\t", " ").replace("\n", " ")
            corrected_clean = corrected.replace("\t", " ").replace("\n", " ")
            f.write(f"{timestamp}\t{language}\t{raw_clean}\t{corrected_clean}\n")

        logger.debug("Logged transcript: lang=%s", language)

    except Exception as e:
        logger.warning("Failed to log transcript: %s", e)
