# NutriVoice AI

A voice-only multilingual food entity resolution engine grounded on local Indian nutrition data.

> **Thesis:** Spoken food terms in any language or script resolve to one canonical DB code — "chawal / चावल / bhaat / ભાત / rice" all land on the same entry. Nutrition output proves the resolution worked. **The LLM parses; Python computes.**

## Architecture

```
Voice Input ──► faster-whisper ──► Gemini Parse ──► 3-Tier Match ──► Serving Expand ──► Nutrition Calc
  (mic)         (transcribe)       (extract items)   (resolve code)   (gram ranges)     (pure Python)
```

### Pipeline

| Stage | Module | Role |
|-------|--------|------|
| **Capture** | `app.py` | Streamlit `st.audio_input()` — voice only, no text entry |
| **Transcribe** | `src/speech.py` | Local faster-whisper (small), auto language ID, native script output |
| **Parse** | `src/parser.py` | Gemini API with strict Pydantic validation |
| **Match** | `src/matcher.py` | 3-tier resolution: exact alias → RapidFuzz ≥85 → semantic embeddings |
| **Expand** | `src/servings.py` | Map (food, unit) → gram ranges; decompose composite dishes |
| **Compute** | `src/nutrition.py` | Pure Python arithmetic: gram range × per-100g values |

### Key Design Decisions

- **No external nutrition APIs.** Nutritionix et al. would perform the entity resolution this project exists to build, and lack Indian food coverage.
- **Native script transcription.** Whisper transcribes to the spoken script (not auto-translate to English) — cross-script matching depends on this.
- **Devanagari accepted for Gujarati.** Whisper's `small` model outputs Devanagari for multiple Indic languages. The alias table handles cross-script mapping without lossy transliteration.
- **Range-based outputs.** Serving weights and nutrition are always low–high ranges, never point estimates — including composite dish decomposition.

## Project Structure

```
├── app.py                      # Streamlit entry point
├── config.py                   # Configuration & env loading
├── src/
│   ├── speech.py               # Voice capture + transcription
│   ├── parser.py               # Gemini food extraction
│   ├── matcher.py              # 3-tier entity resolution
│   ├── servings.py             # Serving expansion
│   ├── nutrition.py            # Nutrition arithmetic
│   └── schema.py               # All Pydantic models
├── data/
│   ├── ifct.csv                # ~40 foods, per-100g nutrients
│   ├── aliases.csv             # Cross-script alias → canonical code
│   ├── servings.csv            # (food, unit) → gram ranges
│   └── recipes.csv             # Composite dish → components
├── eval/
│   ├── run_eval.py             # Evaluation harness
│   └── ground_truth.json       # Test cases
└── tests/
    └── test_speech.py          # Speech module test
```

## Setup

### 1. Clone & install

```bash
git clone <repo-url>
cd nutrivoice-ai
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Run

```bash
streamlit run app.py
```

### 4. Run evaluation

```bash
python eval/run_eval.py
```

## Data

All nutrition data is local in `/data`. CSVs are scaffolded with example rows — populate by hand from IFCT (Indian Food Composition Tables).

| File | Purpose |
|------|---------|
| `ifct.csv` | Per-100g nutrient values (energy, protein, carb, sugar, fat, satfat, fibre, sodium, potassium, calcium, iron) |
| `aliases.csv` | Cross-script aliases mapping to canonical codes (includes Devanagari spellings of Gujarati words) |
| `servings.csv` | Standard serving sizes as gram ranges |
| `recipes.csv` | Composite dish decomposition with range-based component weights |

## Evaluation Results

| Metric | Score |
|--------|-------|
| Cross-Language Consistency | |
| Term Match Accuracy | |
| Serving Resolution Accuracy | |
| Language ID Accuracy | |

*Run `python eval/run_eval.py` and fill in results.*

## Requirements

- Python 3.10+
- Microphone access (for Streamlit audio input)
- Gemini API key
- ~1GB disk for faster-whisper model (downloaded on first run)
- ~100MB for sentence-transformers model (downloaded on first run)
