"""LLM API call to parse transcribed food text into structured items.

Supports two providers (controlled by config.LLM_PROVIDER):
  - "groq"   → Groq Cloud (free tier, Llama 3.3 70B)
  - "gemini"  → Google Gemini (requires billing)

Sends the transcript with a structured prompt, enforces strict
Pydantic validation on the JSON response. Retries once on validation failure.
Includes exponential backoff for 429 rate-limit errors.
"""

import json
import logging
import re
import time

import config
from src.schema import ParsedFoodItem, ParsedMealResponse

logger = logging.getLogger(__name__)

# Retry settings for rate-limit errors
_MAX_RETRIES = 2
_BACKOFF_SECONDS = [5, 10]

# ── Provider-specific clients (cached) ──────────────────
_groq_client = None
_gemini_client = None


def _get_groq_client():
    """Return a cached Groq client."""
    global _groq_client
    if _groq_client is not None:
        return _groq_client
    if not config.GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY not set. Add your Groq API key to .env."
        )
    from groq import Groq
    _groq_client = Groq(api_key=config.GROQ_API_KEY)
    logger.info("Groq client created with model=%s", config.GROQ_MODEL)
    return _groq_client


def _get_gemini_client():
    """Return a cached Gemini client."""
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY not set. Copy .env.example to .env and add your key."
        )
    from google import genai
    _gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
    logger.info("Gemini client created with model=%s", config.GEMINI_MODEL)
    return _gemini_client


# ── Rate-limit helpers ──────────────────────────────────

def _is_rate_limit_error(error: Exception) -> bool:
    """Check if an exception is a 429 rate-limit / quota-exhausted error."""
    error_str = str(error).lower()
    return any(
        keyword in error_str
        for keyword in ["429", "resource_exhausted", "quota", "rate limit", "rate_limit"]
    )


def _is_daily_quota_exhausted(error: Exception) -> bool:
    """Check if the error indicates the daily quota is fully exhausted (limit: 0).

    When daily quota is at 0, retrying is pointless — fail immediately.
    """
    error_str = str(error).lower()
    return "limit: 0" in error_str or "perdayperproject" in error_str


# ── LLM call with backoff ──────────────────────────────

def _call_groq_with_backoff(client, prompt: str) -> str:
    """Call Groq API with backoff on rate-limit errors."""
    last_error = None
    for retry in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "You are a food transcript parser. Return ONLY valid JSON, no markdown fences, no explanation."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=2048,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if _is_rate_limit_error(e):
                wait = _BACKOFF_SECONDS[min(retry, len(_BACKOFF_SECONDS) - 1)]
                logger.warning(
                    "Rate limit hit (attempt %d/%d). Waiting %ds...",
                    retry + 1, _MAX_RETRIES, wait,
                )
                time.sleep(wait)
                last_error = e
            else:
                raise
    raise last_error  # type: ignore[misc]


def _call_gemini_with_backoff(client, prompt: str) -> str:
    """Call Gemini API with backoff on rate-limit errors."""
    last_error = None
    for retry in range(_MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL, contents=prompt
            )
            return response.text.strip()
        except Exception as e:
            if _is_rate_limit_error(e):
                if _is_daily_quota_exhausted(e):
                    logger.error("Daily API quota exhausted (limit: 0). Not retrying.")
                    raise
                wait = _BACKOFF_SECONDS[min(retry, len(_BACKOFF_SECONDS) - 1)]
                logger.warning(
                    "Rate limit hit (attempt %d/%d). Waiting %ds...",
                    retry + 1, _MAX_RETRIES, wait,
                )
                time.sleep(wait)
                last_error = e
            else:
                raise
    raise last_error  # type: ignore[misc]


def _call_llm(prompt: str) -> str:
    """Route the prompt to the configured LLM provider."""
    provider = config.LLM_PROVIDER.lower()
    if provider == "groq":
        client = _get_groq_client()
        return _call_groq_with_backoff(client, prompt)
    elif provider == "gemini":
        client = _get_gemini_client()
        return _call_gemini_with_backoff(client, prompt)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider}. Use 'groq' or 'gemini'.")


# ── Main parse function ────────────────────────────────

def parse_food_transcript(transcript: str, language: str) -> ParsedMealResponse:
    """
    Send transcript to the configured LLM with a structured prompt.

    - Instructs LLM to extract food items with quantities, units, confidence.
    - Enforces strict Pydantic validation on the JSON response.
    - Retries with exponential backoff on 429 rate-limit errors.
    - Retries once on validation failure with error feedback.
    - Raises ValueError on persistent parse failure.

    Args:
        transcript: The food transcript text (may be in any script).
        language: ISO 639-1 language code detected by Whisper.

    Returns:
        ParsedMealResponse with list of ParsedFoodItem.
    """
    prompt = _build_parse_prompt(transcript, language)
    last_error = None

    for attempt in range(2):
        try:
            if attempt == 0:
                raw_text = _call_llm(prompt)
            else:
                # Retry with error feedback
                retry_prompt = (
                    f"{prompt}\n\n"
                    f"PREVIOUS ATTEMPT FAILED VALIDATION:\n{last_error}\n"
                    f"Fix the JSON and try again. Return ONLY valid JSON."
                )
                raw_text = _call_llm(retry_prompt)

            json_str = _extract_json(raw_text)
            data = json.loads(json_str)

            # Validate with Pydantic
            result = ParsedMealResponse.model_validate(data)
            logger.info(
                "Parsed %d food items from transcript (attempt %d, provider=%s)",
                len(result.items),
                attempt + 1,
                config.LLM_PROVIDER,
            )
            return result

        except json.JSONDecodeError as e:
            last_error = f"JSON decode error: {e}"
            logger.warning("Attempt %d: %s", attempt + 1, last_error)
        except Exception as e:
            last_error = f"Validation/API error: {e}"
            logger.warning("Attempt %d: %s", attempt + 1, last_error)

    raise ValueError(
        f"Failed to parse food transcript after 2 attempts. Last error: {last_error}"
    )


def _build_parse_prompt(transcript: str, language: str) -> str:
    """
    Build the system + user prompt for the LLM.

    Instructs: return JSON matching ParsedMealResponse schema.
    """
    schema_example = json.dumps(
        {
            "items": [
                {
                    "spoken_term": "दाल",
                    "english_guess": "dal",
                    "quantity": 1.0,
                    "unit": "katori",
                    "qty_confidence": 0.9,
                }
            ]
        },
        ensure_ascii=False,
        indent=2,
    )

    return f"""You are a food transcript parser for an Indian nutrition system.

TASK: Extract every food item mentioned in the transcript below. The transcript may be in any Indian language or script, or code-mixed with English.

TRANSCRIPT (detected language: {language}):
"{transcript}"

For each food item, extract:
- spoken_term: the food term EXACTLY as it appears in the transcript, in its original script. Do NOT translate.
- english_guess: your best English equivalent for the food (e.g. "dal", "rice", "roti")
- quantity: the numeric quantity mentioned (default 1.0 if not stated)
- unit: the unit mentioned (e.g. "plate", "bowl", "katori", "piece", "glass", "cup"). Default "serving" if not stated.
- qty_confidence: how confident you are that the quantity and unit were explicitly stated (0.0 = completely assumed, 1.0 = clearly stated)

RULES:
1. Preserve the ORIGINAL script of spoken_term — do not romanize or translate it.
2. If quantity is not explicitly stated, set quantity=1.0 and qty_confidence to a low value (0.1-0.3).
3. If unit is not explicitly stated, set unit="serving" and lower qty_confidence.
4. "dosas" with quantity 2 means quantity=2.0, unit="piece".
5. Parse numbers in any language (e.g. "दो" = 2, "एक" = 1).
6. Return ONLY valid JSON, no markdown fences, no explanation.

EXPECTED JSON FORMAT:
{schema_example}

Return ONLY the JSON object. No other text."""


def _extract_json(text: str) -> str:
    """
    Extract JSON from LLM response, stripping markdown fences if present.
    """
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()
