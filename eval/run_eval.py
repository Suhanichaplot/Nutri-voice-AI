"""Evaluation harness — runs on uncorrected transcripts only.

Reports separately:
  - Cross-language consistency (headline metric)
  - Term match accuracy
  - Serving resolution accuracy
  - Language ID accuracy

The edit feature can't inflate results because eval uses raw transcripts.
"""

import json
import logging
import sys
from pathlib import Path

# Add project root for imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import config
from src.speech import transcribe_audio
from src.parser import parse_food_transcript
from src.matcher import (
    load_alias_index,
    load_food_names,
    load_embeddings,
    match_term,
)
from src.servings import expand_serving, load_servings_table, load_recipes_table
from src.schema import MatchResult

logger = logging.getLogger(__name__)


def load_ground_truth(path: Path | None = None) -> list[dict]:
    """Load eval/ground_truth.json."""
    if path is None:
        path = config.EVAL_DIR / "ground_truth.json"
    if not path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data.get("examples", [])


def eval_cross_language_consistency(results: list[dict]) -> dict:
    """
    Headline metric: same food spoken in different languages
    should resolve to the same canonical code.

    Groups results by cross_language_group, checks if all clips in a group
    resolved to the same set of codes.

    Reports: total groups, consistent groups, consistency rate.
    """
    groups: dict[str, list[set[str]]] = {}

    for r in results:
        group = r.get("cross_language_group")
        if not group:
            continue
        codes = set(r.get("matched_codes", []))
        if group not in groups:
            groups[group] = []
        groups[group].append(codes)

    if not groups:
        return {"total_groups": 0, "consistent_groups": 0, "consistency_rate": 0.0}

    total = len(groups)
    consistent = 0
    for group_name, code_sets in groups.items():
        # All clips in group should have the same codes
        if all(cs == code_sets[0] for cs in code_sets):
            consistent += 1

    return {
        "total_groups": total,
        "consistent_groups": consistent,
        "consistency_rate": round(consistent / total, 4) if total > 0 else 0.0,
    }


def eval_term_match_accuracy(results: list[dict]) -> dict:
    """
    Compare matched codes against ground truth codes.

    Reports: total terms, correct matches, accuracy.
    """
    total = 0
    correct = 0

    for r in results:
        for expected in r.get("expected_items", []):
            total += 1
            expected_code = expected["expected_code"]
            if expected_code in r.get("matched_codes", []):
                correct += 1

    return {
        "total_terms": total,
        "correct_matches": correct,
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
    }


def eval_serving_resolution_accuracy(results: list[dict]) -> dict:
    """
    Compare resolved gram ranges against expected ranges.
    A resolution is 'correct' if the resolved range overlaps with expected range.

    Reports: total items, within-tolerance count, accuracy.
    """
    total = 0
    within_tolerance = 0

    for r in results:
        for expected in r.get("expected_items", []):
            total += 1
            exp_low = expected.get("expected_gram_low", 0)
            exp_high = expected.get("expected_gram_high", 0)
            exp_code = expected["expected_code"]

            # Find matching resolved item
            for resolved in r.get("resolved_items", []):
                if resolved.get("food_code") == exp_code:
                    res_low = resolved.get("gram_low", 0)
                    res_high = resolved.get("gram_high", 0)
                    # Check overlap: ranges overlap if res_low <= exp_high and res_high >= exp_low
                    if res_low <= exp_high and res_high >= exp_low:
                        within_tolerance += 1
                    break

    return {
        "total_items": total,
        "within_tolerance": within_tolerance,
        "accuracy": round(within_tolerance / total, 4) if total > 0 else 0.0,
    }


def eval_language_id_accuracy(results: list[dict]) -> dict:
    """
    Compare detected language against ground truth language.

    Reports: total clips, correct IDs, accuracy.
    """
    total = len(results)
    correct = sum(
        1
        for r in results
        if r.get("detected_language") == r.get("expected_language")
    )

    return {
        "total_clips": total,
        "correct_ids": correct,
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
    }


def _run_pipeline_for_clip(clip: dict) -> dict:
    """Run the full pipeline on a single test clip and collect results."""
    audio_path = project_root / clip["audio_path"]
    result = {
        "clip_id": clip["clip_id"],
        "expected_language": clip.get("expected_language"),
        "expected_items": clip.get("expected_items", []),
        "cross_language_group": clip.get("cross_language_group"),
        "matched_codes": [],
        "resolved_items": [],
        "detected_language": None,
        "error": None,
    }

    try:
        # Transcribe (raw — no edits)
        transcript = transcribe_audio(audio_path)
        result["detected_language"] = transcript.language
        result["raw_transcript"] = transcript.raw_text

        # Parse
        parsed = parse_food_transcript(transcript.raw_text, transcript.language)

        # Match
        alias_index = load_alias_index()
        food_names = load_food_names()
        embeddings = load_embeddings()
        servings_df = load_servings_table()
        recipes_df = load_recipes_table()

        for item in parsed.items:
            match = match_term(
                spoken_term=item.spoken_term,
                english_guess=item.english_guess,
                alias_index=alias_index,
                food_names=food_names,
                embeddings=embeddings,
            )
            if isinstance(match, MatchResult):
                result["matched_codes"].append(match.food_code)

                # Expand serving
                resolved = expand_serving(
                    match=match,
                    quantity=item.quantity,
                    unit=item.unit,
                    qty_confidence=item.qty_confidence,
                    spoken_term=item.spoken_term,
                    servings_df=servings_df,
                    recipes_df=recipes_df,
                    food_names=food_names,
                )
                for r in resolved:
                    result["resolved_items"].append(r.model_dump())

    except Exception as e:
        result["error"] = str(e)
        logger.error("Pipeline error for clip %s: %s", clip["clip_id"], e)

    return result


def run_full_eval() -> dict:
    """
    Run all four eval metrics, print summary table, return results dict.
    """
    config.load_config()

    ground_truth = load_ground_truth()
    if not ground_truth:
        print("No ground truth examples found. Add entries to eval/ground_truth.json.")
        return {}

    print(f"Running eval on {len(ground_truth)} clips...\n")

    # Run pipeline on each clip
    results = []
    for clip in ground_truth:
        print(f"  Processing: {clip['clip_id']}...")
        result = _run_pipeline_for_clip(clip)
        results.append(result)
        if result.get("error"):
            print(f"    ERROR: {result['error']}")
        else:
            print(f"    Language: {result['detected_language']} | "
                  f"Codes: {result['matched_codes']}")

    print()

    # Compute metrics
    metrics = {
        "cross_language_consistency": eval_cross_language_consistency(results),
        "term_match_accuracy": eval_term_match_accuracy(results),
        "serving_resolution_accuracy": eval_serving_resolution_accuracy(results),
        "language_id_accuracy": eval_language_id_accuracy(results),
    }

    # Print summary
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"{'Metric':<35} {'Score':>10}")
    print("-" * 60)
    print(f"{'Cross-Language Consistency':<35} {metrics['cross_language_consistency']['consistency_rate']:>10.1%}")
    print(f"{'Term Match Accuracy':<35} {metrics['term_match_accuracy']['accuracy']:>10.1%}")
    print(f"{'Serving Resolution Accuracy':<35} {metrics['serving_resolution_accuracy']['accuracy']:>10.1%}")
    print(f"{'Language ID Accuracy':<35} {metrics['language_id_accuracy']['accuracy']:>10.1%}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    run_full_eval()
