"""Streamlit entry point — voice-only UI for NutriVoice AI.

Dark theme, prominent mic button, clean loading states.
Full nutrient panel as low–high ranges.
Breakdown table: Spoken Term, Matched Entity, Input Qty, Resolved Grams, Matching Method, Confidence.
"""

import logging
import sys

import streamlit as st

# Configure logging before other imports
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)

import config
from src.speech import transcribe_bytes, log_transcript
from src.parser import parse_food_transcript
from src.matcher import (
    load_alias_index,
    load_food_names,
    load_embeddings,
    match_term,
)
from src.servings import expand_serving, load_servings_table, load_recipes_table
from src.nutrition import compute_nutrition, load_ifct
from src.schema import MatchResult, UnmatchedTerm

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="NutriVoice AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_styles() -> None:
    """Inject custom dark-theme CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        /* Global */
        .stApp {
            font-family: 'Inter', sans-serif;
        }

        /* Header */
        .main-header {
            text-align: center;
            padding: 1.5rem 0 1rem 0;
        }
        .main-header h1 {
            font-size: 2.4rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }
        .main-header p {
            color: #94a3b8;
            font-size: 0.95rem;
            font-weight: 300;
        }

        /* Nutrient card grid */
        .nutrient-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
            gap: 0.75rem;
            margin: 1rem 0;
        }
        .nutrient-card {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(168, 85, 247, 0.08));
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-radius: 12px;
            padding: 1rem;
            text-align: center;
            transition: transform 0.2s, border-color 0.2s;
        }
        .nutrient-card:hover {
            transform: translateY(-2px);
            border-color: rgba(99, 102, 241, 0.5);
        }
        .nutrient-card .label {
            font-size: 0.75rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.3rem;
        }
        .nutrient-card .value {
            font-size: 1.15rem;
            font-weight: 600;
            color: #e2e8f0;
        }
        .nutrient-card .unit {
            font-size: 0.7rem;
            color: #64748b;
        }
        .nutrient-card.energy {
            background: linear-gradient(135deg, rgba(251, 191, 36, 0.12), rgba(245, 158, 11, 0.08));
            border-color: rgba(251, 191, 36, 0.3);
            grid-column: span 2;
        }
        .nutrient-card.energy .value {
            font-size: 1.6rem;
            color: #fbbf24;
        }

        /* Mic section */
        .mic-section {
            text-align: center;
            padding: 1.5rem 0;
        }

        /* Status badges */
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 500;
        }
        .badge-green {
            background: rgba(34, 197, 94, 0.15);
            color: #22c55e;
            border: 1px solid rgba(34, 197, 94, 0.3);
        }
        .badge-yellow {
            background: rgba(234, 179, 8, 0.15);
            color: #eab308;
            border: 1px solid rgba(234, 179, 8, 0.3);
        }
        .badge-red {
            background: rgba(239, 68, 68, 0.15);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }

        /* Assumed quantity notice */
        .assumed-notice {
            background: rgba(234, 179, 8, 0.1);
            border: 1px solid rgba(234, 179, 8, 0.25);
            border-radius: 8px;
            padding: 0.6rem 1rem;
            color: #eab308;
            font-size: 0.85rem;
            margin: 0.5rem 0;
        }

        /* Unmatched notice */
        .unmatched-notice {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.25);
            border-radius: 8px;
            padding: 0.6rem 1rem;
            color: #ef4444;
            font-size: 0.85rem;
            margin: 0.5rem 0;
        }

        /* Transcript area */
        .transcript-info {
            background: rgba(99, 102, 241, 0.06);
            border: 1px solid rgba(99, 102, 241, 0.15);
            border-radius: 8px;
            padding: 0.5rem 0.8rem;
            font-size: 0.8rem;
            color: #94a3b8;
            margin: 0.3rem 0;
        }

        /* Divider */
        .section-divider {
            border: 0;
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(99, 102, 241, 0.3), transparent);
            margin: 1.5rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """
    Streamlit app flow:
    1. Audio capture via st.audio_input (mic only, no text input).
    2. Transcribe -> show editable text area.
    3. Parse -> Match -> Expand -> Compute.
    4. Display: nutrient panel (low-high ranges), breakdown table.
    5. Handle unmatched terms, assumed quantities, loading states.
    """
    config.load_config()
    _inject_styles()

    # ── Header ──────────────────────────────────────────
    st.markdown(
        """
        <div class="main-header">
            <h1>🎙️ NutriVoice AI</h1>
            <p>Speak your meal in any language — get instant nutrition facts</p>
        </div>
        <hr class="section-divider">
        """,
        unsafe_allow_html=True,
    )

    # ── Mic input ───────────────────────────────────────
    st.markdown('<div class="mic-section">', unsafe_allow_html=True)
    audio_data = st.audio_input(
        "🎤 Tap the mic and describe what you ate",
        key="voice_input",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if audio_data is None:
        st.markdown(
            """
            <div style="text-align: center; padding: 2rem; color: #64748b;">
                <p style="font-size: 1.2rem;">🍽️ Record your meal to get started</p>
                <p style="font-size: 0.85rem;">
                    Speak in Hindi, Gujarati, English, or mix languages.<br>
                    Example: <em>"दो रोटी और एक कटोरी दाल"</em>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ── Step 1: Transcribe ──────────────────────────────
    with st.spinner("🎧 Transcribing audio..."):
        try:
            transcript_result = transcribe_bytes(audio_data.getvalue(), suffix=".wav")
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            return

    st.markdown(
        f"""
        <div class="transcript-info">
            Detected: <strong>{transcript_result.language.upper()}</strong>
            &nbsp;|&nbsp; Confidence: <strong>{transcript_result.language_confidence:.0%}</strong>
            &nbsp;|&nbsp; Duration: <strong>{transcript_result.audio_duration_s:.1f}s</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Editable transcript — edits re-run pipeline from parse step
    raw_transcript = transcript_result.raw_text
    edited_transcript = st.text_area(
        "Transcript (edit to correct, then press Ctrl+Enter):",
        value=raw_transcript,
        height=80,
        key="transcript_edit",
    )

    # Log raw vs corrected
    if edited_transcript != raw_transcript:
        log_transcript(raw_transcript, edited_transcript, transcript_result.language)

    # Use the (possibly edited) transcript for the rest of the pipeline
    active_transcript = edited_transcript.strip()
    if not active_transcript:
        st.warning("Empty transcript. Please record again.")
        return

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Step 2: Parse ───────────────────────────────────
    with st.spinner("🧠 Parsing food items with Gemini..."):
        try:
            parsed = parse_food_transcript(
                active_transcript, transcript_result.language
            )
        except Exception as e:
            err_str = str(e).lower()
            if any(k in err_str for k in ["429", "resource_exhausted", "quota"]):
                st.error(
                    "⏳ **Gemini API quota exceeded.** Your free-tier limit has been "
                    "reached. Please wait a few minutes and try again, or upgrade "
                    "your plan at [Google AI Studio](https://aistudio.google.com)."
                )
            else:
                st.error(f"Parsing failed: {e}")
            return

    if not parsed.items:
        st.warning("No food items detected in the transcript.")
        return

    # ── Step 3: Match ───────────────────────────────────
    with st.spinner("🔍 Resolving food entities..."):
        alias_index = load_alias_index()
        food_names = load_food_names()
        embeddings = load_embeddings()

        matches = []
        unmatched = []
        for item in parsed.items:
            result = match_term(
                spoken_term=item.spoken_term,
                english_guess=item.english_guess,
                alias_index=alias_index,
                food_names=food_names,
                embeddings=embeddings,
            )
            if isinstance(result, MatchResult):
                matches.append((item, result))
            else:
                unmatched.append((item, result))

    # ── Step 4: Expand servings ─────────────────────────
    with st.spinner("📏 Expanding servings..."):
        servings_df = load_servings_table()
        recipes_df = load_recipes_table()

        all_resolved: list = []
        for item, match in matches:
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
            all_resolved.extend(resolved)

    # ── Step 5: Compute nutrition ───────────────────────
    with st.spinner("🧮 Computing nutrition..."):
        ifct_df = load_ifct()
        nutrition = compute_nutrition(all_resolved, ifct_df)

    # ── Render results ──────────────────────────────────
    _render_nutrient_panel(nutrition.totals)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # Assumed quantities notice
    assumed_items = [item for item in nutrition.items if item.qty_assumed]
    if assumed_items:
        names = ", ".join(
            f"**{item.spoken_term}** (1 {item.input_unit})" for item in assumed_items
        )
        st.markdown(
            f'<div class="assumed-notice">⚠️ Quantity not stated for: {names} — assumed 1 standard serving.</div>',
            unsafe_allow_html=True,
        )

    _render_breakdown_table(nutrition.items, ifct_df)

    if unmatched:
        _render_unmatched(unmatched)


def _render_nutrient_panel(totals: list) -> None:
    """Render the full nutrient panel with low–high ranges."""
    st.markdown("### 📊 Nutrition Summary")

    cards_html = ""
    for nr in totals:
        extra_class = " energy" if nr.nutrient == "Energy" else ""
        low_fmt = f"{nr.low:.0f}" if nr.low > 10 else f"{nr.low:.1f}"
        high_fmt = f"{nr.high:.0f}" if nr.high > 10 else f"{nr.high:.1f}"
        cards_html += f"""<div class="nutrient-card{extra_class}">
            <div class="label">{nr.nutrient}</div>
            <div class="value">{low_fmt} &ndash; {high_fmt}</div>
            <div class="unit">{nr.unit}</div>
        </div>"""

    # Count cards to estimate height
    num_cards = len(totals)
    rows = (num_cards + 3) // 4  # ~4 cards per row in the grid
    panel_height = max(200, rows * 120 + 40)

    full_html = f"""
    <style>
        body {{ margin: 0; padding: 0; background: transparent; font-family: 'Inter', sans-serif; }}
        .nutrient-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
            gap: 0.75rem;
            margin: 0;
            padding: 0.5rem 0;
        }}
        .nutrient-card {{
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(168, 85, 247, 0.08));
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-radius: 12px;
            padding: 1rem;
            text-align: center;
            transition: transform 0.2s, border-color 0.2s;
        }}
        .nutrient-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(99, 102, 241, 0.5);
        }}
        .nutrient-card .label {{
            font-size: 0.75rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.3rem;
        }}
        .nutrient-card .value {{
            font-size: 1.15rem;
            font-weight: 600;
            color: #e2e8f0;
        }}
        .nutrient-card .unit {{
            font-size: 0.7rem;
            color: #64748b;
        }}
        .nutrient-card.energy {{
            background: linear-gradient(135deg, rgba(251, 191, 36, 0.12), rgba(245, 158, 11, 0.08));
            border-color: rgba(251, 191, 36, 0.3);
            grid-column: span 2;
        }}
        .nutrient-card.energy .value {{
            font-size: 1.6rem;
            color: #fbbf24;
        }}
    </style>
    <div class="nutrient-grid">{cards_html}</div>
    """
    import streamlit.components.v1 as components
    components.html(full_html, height=panel_height, scrolling=False)



def _render_breakdown_table(items: list, ifct_df=None) -> None:
    """Render per-item nutrition: Food | Qty | Calories | Protein | Carbs | Fat | Fibre."""
    st.markdown("### 🍽️ Per-Item Nutrition")

    if ifct_df is None:
        ifct_df = load_ifct()

    rows_data = []
    for item in items:
        # Look up per-100g values
        food_code = item.food_code
        if food_code in ifct_df.index:
            row = ifct_df.loc[food_code]
            avg_grams = (item.gram_low + item.gram_high) / 2.0
            calories = round(avg_grams * float(row.get("energy", 0)) / 100, 1)
            protein = round(avg_grams * float(row.get("protein", 0)) / 100, 1)
            carbs = round(avg_grams * float(row.get("carb", 0)) / 100, 1)
            fat = round(avg_grams * float(row.get("fat", 0)) / 100, 1)
            fibre = round(avg_grams * float(row.get("fibre", 0)) / 100, 1)
        else:
            calories = protein = carbs = fat = fibre = 0.0

        rows_data.append(
            {
                "Food": item.canonical_name,
                "Quantity": f"{item.input_qty:.0f} {item.input_unit}",
                "Calories (kcal)": calories,
                "Protein (g)": protein,
                "Carbs (g)": carbs,
                "Fat (g)": fat,
                "Fibre (g)": fibre,
            }
        )

    if rows_data:
        st.dataframe(
            rows_data,
            use_container_width=True,
            hide_index=True,
        )


def _render_unmatched(unmatched: list) -> None:
    """Surface unmatched terms with clear messaging."""
    st.markdown("### ❌ Unmatched Terms")
    for item, um in unmatched:
        st.markdown(
            f"""
            <div class="unmatched-notice">
                <strong>{um.spoken_term}</strong> (guess: {um.english_guess})<br>
                Reason: {um.reason}
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
