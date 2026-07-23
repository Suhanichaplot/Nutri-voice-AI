"""Central configuration. Loads .env, exposes typed settings."""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Paths ───────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
EVAL_DIR: Path = PROJECT_ROOT / "eval"
TRANSCRIPT_LOG: Path = PROJECT_ROOT / "transcript_log.tsv"

# ── Whisper ─────────────────────────────────────────────
WHISPER_MODEL_SIZE: str = "small"
WHISPER_DEVICE: str = "cpu"
WHISPER_COMPUTE_TYPE: str = "int8"

# ── Gemini ──────────────────────────────────────────────
GEMINI_API_KEY: str = ""
GEMINI_MODEL: str = "gemini-2.0-flash"

# ── Groq ────────────────────────────────────────────────
GROQ_API_KEY: str = ""
GROQ_MODEL: str = "llama-3.3-70b-versatile"
LLM_PROVIDER: str = "groq"  # "groq" or "gemini"

# ── Matcher ─────────────────────────────────────────────
FUZZ_THRESHOLD: int = 85
SEMANTIC_THRESHOLD: float = 0.75
EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"


def load_config() -> None:
    """Load .env and populate module-level constants."""
    global GEMINI_API_KEY, WHISPER_MODEL_SIZE, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE
    global GEMINI_MODEL, FUZZ_THRESHOLD, SEMANTIC_THRESHOLD, EMBEDDING_MODEL
    global GROQ_API_KEY, GROQ_MODEL, LLM_PROVIDER

    load_dotenv(PROJECT_ROOT / ".env")

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", GROQ_MODEL)
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", LLM_PROVIDER)
    WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", WHISPER_MODEL_SIZE)
    WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", WHISPER_DEVICE)
    WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", WHISPER_COMPUTE_TYPE)
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    FUZZ_THRESHOLD = int(os.getenv("FUZZ_THRESHOLD", str(FUZZ_THRESHOLD)))
    SEMANTIC_THRESHOLD = float(os.getenv("SEMANTIC_THRESHOLD", str(SEMANTIC_THRESHOLD)))
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL)
