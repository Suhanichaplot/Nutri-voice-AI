"""3-tier entity resolution: exact alias -> fuzzy -> semantic.

Resolves spoken food terms to canonical IFCT codes via:
  1. Exact alias lookup (normalized)
  2. RapidFuzz best match >= threshold
  3. Semantic embedding cosine similarity >= threshold
"""

import logging
import pickle
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sentence_transformers import SentenceTransformer

import config
from src.schema import MatchResult, UnmatchedTerm

logger = logging.getLogger(__name__)

# Module-level caches
_alias_index: dict[str, str] | None = None
_food_names: dict[str, str] | None = None
_embeddings_cache: tuple | None = None  # (model, corpus_embeddings, corpus_labels, corpus_codes)


def load_alias_index() -> dict[str, str]:
    """
    Load aliases.csv into a normalized lookup dict.

    Keys are lowercased + stripped aliases, values are canonical codes.
    Caches after first load.
    """
    global _alias_index
    if _alias_index is not None:
        return _alias_index

    csv_path = config.DATA_DIR / "aliases.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Aliases file not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    _alias_index = {}
    for _, row in df.iterrows():
        alias = str(row["alias"]).strip().lower()
        code = str(row["code"]).strip()
        _alias_index[alias] = code

    logger.info("Loaded %d aliases from %s", len(_alias_index), csv_path.name)
    return _alias_index


def load_food_names() -> dict[str, str]:
    """
    Load ifct.csv and return {code: name} mapping.

    Also used to build the list of all matchable names for fuzzy/semantic search.
    Caches after first load.
    """
    global _food_names
    if _food_names is not None:
        return _food_names

    csv_path = config.DATA_DIR / "ifct.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"IFCT file not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    _food_names = {}
    for _, row in df.iterrows():
        code = str(row["code"]).strip()
        name = str(row["name"]).strip()
        _food_names[code] = name

    logger.info("Loaded %d food entries from %s", len(_food_names), csv_path.name)
    return _food_names


def load_embeddings() -> tuple:
    """
    Load/build sentence-transformer embeddings for all food names + aliases.

    Caches embeddings to disk after first build.
    Returns (model, corpus_embeddings, corpus_labels, corpus_codes) tuple.
    """
    global _embeddings_cache
    if _embeddings_cache is not None:
        return _embeddings_cache

    cache_dir = config.DATA_DIR / "embeddings_cache"
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / "corpus_embeddings.pkl"

    model = SentenceTransformer(config.EMBEDDING_MODEL)

    # Build corpus: all aliases + all food names
    alias_index = load_alias_index()
    food_names = load_food_names()

    corpus_labels = []  # the text strings
    corpus_codes = []   # corresponding canonical codes

    # Add food names
    for code, name in food_names.items():
        corpus_labels.append(name.lower())
        corpus_codes.append(code)

    # Add aliases
    for alias, code in alias_index.items():
        if alias not in corpus_labels:  # avoid duplicates
            corpus_labels.append(alias)
            corpus_codes.append(code)

    # Try loading cached embeddings
    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
            if (
                cached.get("labels") == corpus_labels
                and cached.get("model_name") == config.EMBEDDING_MODEL
            ):
                logger.info("Loaded cached embeddings (%d items)", len(corpus_labels))
                _embeddings_cache = (
                    model,
                    cached["embeddings"],
                    corpus_labels,
                    corpus_codes,
                )
                return _embeddings_cache
        except Exception as e:
            logger.warning("Cache invalid, rebuilding: %s", e)

    # Build fresh embeddings
    logger.info("Building embeddings for %d corpus items...", len(corpus_labels))
    corpus_embeddings = model.encode(corpus_labels, convert_to_numpy=True, show_progress_bar=False)

    # Cache to disk
    try:
        with open(cache_file, "wb") as f:
            pickle.dump(
                {
                    "labels": corpus_labels,
                    "embeddings": corpus_embeddings,
                    "model_name": config.EMBEDDING_MODEL,
                },
                f,
            )
        logger.info("Cached embeddings to %s", cache_file)
    except Exception as e:
        logger.warning("Failed to cache embeddings: %s", e)

    _embeddings_cache = (model, corpus_embeddings, corpus_labels, corpus_codes)
    return _embeddings_cache


def match_term(
    spoken_term: str,
    english_guess: str,
    alias_index: dict[str, str] | None = None,
    food_names: dict[str, str] | None = None,
    embeddings: tuple | None = None,
) -> Union[MatchResult, UnmatchedTerm]:
    """
    Resolve a single food term via 3 tiers (in order):
      1. Exact alias match (spoken_term or english_guess)
      2. RapidFuzz best match >= 85 score
      3. Semantic embedding cosine similarity >= threshold

    Returns MatchResult on success, UnmatchedTerm on failure.
    """
    if alias_index is None:
        alias_index = load_alias_index()
    if food_names is None:
        food_names = load_food_names()
    if embeddings is None:
        embeddings = load_embeddings()

    # ── Tier 1: Exact alias ─────────────────────────────
    code = _exact_match(spoken_term, alias_index)
    if code is None:
        code = _exact_match(english_guess, alias_index)
    if code is not None:
        canonical_name = food_names.get(code, code)
        logger.debug("Exact match: '%s' -> %s", spoken_term, code)
        return MatchResult(
            food_code=code,
            canonical_name=canonical_name,
            confidence=1.0,
            method="exact_alias",
        )

    # ── Tier 2: Fuzzy match ─────────────────────────────
    all_candidates = list(alias_index.keys()) + [
        name.lower() for name in food_names.values()
    ]
    fuzzy_result = _fuzzy_match(spoken_term, all_candidates)
    if fuzzy_result is None:
        fuzzy_result = _fuzzy_match(english_guess, all_candidates)
    if fuzzy_result is not None:
        best_match, score = fuzzy_result
        # Resolve the matched string back to a code
        code = alias_index.get(best_match)
        if code is None:
            # It matched a food name, find the code
            for c, n in food_names.items():
                if n.lower() == best_match:
                    code = c
                    break
        if code is not None:
            canonical_name = food_names.get(code, code)
            logger.debug(
                "Fuzzy match: '%s' -> %s (score=%.1f)", spoken_term, code, score
            )
            return MatchResult(
                food_code=code,
                canonical_name=canonical_name,
                confidence=round(score / 100.0, 4),
                method="fuzzy",
            )

    # ── Tier 3: Semantic match ──────────────────────────
    model, corpus_embeddings, corpus_labels, corpus_codes = embeddings
    # Try both spoken_term and english_guess
    for term in [spoken_term, english_guess]:
        sem_result = _semantic_match(term, model, corpus_embeddings, corpus_labels)
        if sem_result is not None:
            best_label, sim_score = sem_result
            # Find the code for the matched label
            idx = corpus_labels.index(best_label)
            code = corpus_codes[idx]
            canonical_name = food_names.get(code, code)
            logger.debug(
                "Semantic match: '%s' -> %s (sim=%.4f)", term, code, sim_score
            )
            return MatchResult(
                food_code=code,
                canonical_name=canonical_name,
                confidence=round(sim_score, 4),
                method="semantic",
            )

    # ── No match ────────────────────────────────────────
    logger.warning("Unmatched term: '%s' / '%s'", spoken_term, english_guess)
    return UnmatchedTerm(
        spoken_term=spoken_term,
        english_guess=english_guess,
        reason="No match found across exact alias, fuzzy, or semantic tiers",
    )


def _exact_match(term: str, alias_index: dict[str, str]) -> str | None:
    """Normalize and look up in alias index. Returns code or None."""
    normalized = term.strip().lower()
    return alias_index.get(normalized)


def _fuzzy_match(
    term: str, candidates: list[str]
) -> tuple[str, float] | None:
    """
    RapidFuzz extractOne against candidates.

    Returns (best_match, score) if score >= FUZZ_THRESHOLD, else None.
    """
    if not term or not candidates:
        return None

    normalized = term.strip().lower()
    result = process.extractOne(
        normalized,
        candidates,
        scorer=fuzz.WRatio,
        score_cutoff=config.FUZZ_THRESHOLD,
    )
    if result is not None:
        match_str, score, _ = result
        return (match_str, score)
    return None


def _semantic_match(
    term: str,
    model: SentenceTransformer,
    corpus_embeddings: np.ndarray,
    corpus_labels: list[str],
) -> tuple[str, float] | None:
    """
    Encode term, cosine similarity against corpus.

    Returns (best_label, similarity_score) if above threshold, else None.
    """
    if not term.strip():
        return None

    term_embedding = model.encode([term.strip().lower()], convert_to_numpy=True)

    # Cosine similarity
    similarities = np.dot(corpus_embeddings, term_embedding.T).flatten()
    norms_corpus = np.linalg.norm(corpus_embeddings, axis=1)
    norm_term = np.linalg.norm(term_embedding)
    if norm_term == 0:
        return None
    similarities = similarities / (norms_corpus * norm_term + 1e-10)

    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])

    if best_score >= config.SEMANTIC_THRESHOLD:
        return (corpus_labels[best_idx], best_score)
    return None
