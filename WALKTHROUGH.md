# NutriVoice AI — Complete Code Walkthrough

**In one sentence:** You speak what you ate (in any Indian language), and the app tells you the calories and nutrients.

---

## The Big Idea

Imagine you just had lunch and you say:

> "दो रोटी और एक कटोरी दाल" (two rotis and one bowl of dal)

NutriVoice AI will:
1. **Listen** to your voice
2. **Convert** your speech to text (keeping it in Hindi/Gujarati/whatever you spoke)
3. **Understand** what foods you mentioned and how much
4. **Look up** each food in a local Indian nutrition database
5. **Calculate** calories, protein, carbs, fat, etc. and show you the results

**Important rule:** "The LLM parses, Python computes." The AI (Groq/Gemini) only *understands* what foods you said. All the actual number crunching (calories, grams, etc.) is done by plain Python code using local CSV data. This makes the numbers trustworthy — no AI hallucination in the math.

---

## How the App Works — 6 Steps

```
You Speak → Whisper (voice to text) → AI Parser (find food items) → Matcher (find in database) → Servings (convert to grams) → Nutrition (calculate calories)
```

**Think of it like a factory assembly line:**

| Step | What Happens | Which File Does It | Example |
|------|-------------|-------------------|---------|
| 1. Capture | Mic records your voice | app.py | You press the mic button |
| 2. Transcribe | Voice becomes text | src/speech.py | Audio becomes "दो रोटी और एक कटोरी दाल" |
| 3. Parse | Text becomes a list of foods | src/parser.py | "रोटी qty=2" and "दाल qty=1 katori" |
| 4. Match | Food names become database codes | src/matcher.py | "रोटी" becomes code ROTI |
| 5. Expand | "2 pieces" becomes gram weight | src/servings.py | 2 roti = 60g to 80g |
| 6. Compute | Grams become calories/protein/etc | src/nutrition.py | 70g roti = 208 kcal |

---

## Every File Explained (Simple Language)

---

### .env — The Passwords File

```
GROQ_API_KEY=gsk_...     (your Groq password)
GEMINI_API_KEY=AQ...      (your Google AI password)
WHISPER_MODEL_SIZE=small  (how big the voice model is)
LLM_PROVIDER=groq        (which AI to use)
```

**What:** A simple text file with your secret API keys and settings.

**Why:** You never put passwords directly in your code (security risk). This file is in .gitignore so it never gets uploaded to GitHub.

**Settings explained:**
- `GROQ_API_KEY` — Your key for Groq's free AI service (used for food parsing)
- `GEMINI_API_KEY` — Your key for Google's AI (backup option)
- `LLM_PROVIDER=groq` — Tells the app to use Groq (free). Change to `gemini` to use Google's AI
- `WHISPER_MODEL_SIZE=small` — The speech-to-text model size. "small" is a good balance of speed and accuracy
- `WHISPER_DEVICE=cpu` — Run on CPU. Use `cuda` if you have an NVIDIA GPU for faster processing
- `FUZZ_THRESHOLD=85` — How similar a word must be to match (0=anything matches, 100=exact only)
- `SEMANTIC_THRESHOLD=0.75` — How similar the meaning must be (0=anything, 1=identical)

---

### config.py — The Settings Loader

**What it does:** Reads the .env file and makes all settings available to every other file.

**How other files use it:**
```python
import config
print(config.GROQ_API_KEY)    # prints your Groq key
print(config.FUZZ_THRESHOLD)  # prints 85
```

**Why it exists:** Without this, every file would have to read .env separately. This loads everything once in one place.

**Key function:** `load_config()` — called once when the app starts. Uses `python-dotenv` library to read .env.

---

### src/schema.py — The Data Templates

**What it does:** Defines the **shape** of data at each step. Like a form that data must fill out correctly.

**Why it matters:** Without these templates, you'd pass around messy dictionaries and hope the right data is there. These catch errors early — if the AI returns bad data, the app catches it immediately instead of crashing later.

**Think of it like this:** If the pipeline is a postal service, schema.py defines the envelope sizes. Every station knows exactly what to expect inside.

**The templates:**

| Template Name | Used After | What's Inside |
|--------------|-----------|---------------|
| TranscriptResult | Step 2 (speech to text) | The text, language detected (hi/gu/en), confidence score, audio length |
| ParsedFoodItem | Step 3 (AI parsing) | One food: "रोटी", english guess "roti", quantity 2, unit "piece", confidence 0.9 |
| ParsedMealResponse | Step 3 (AI parsing) | A list of ParsedFoodItems |
| MatchResult | Step 4 (matching) | Database code (ROTI), name, confidence, which method matched it |
| UnmatchedTerm | Step 4 (matching) | A food that couldn't be found in the database |
| ResolvedServing | Step 5 (servings) | Food code, gram range (60-80g), whether quantity was guessed |
| NutrientRange | Step 6 (nutrition) | One nutrient value: "Protein, 5.2 to 6.9, grams" |
| NutritionResult | Step 6 (nutrition) | All items + total nutrient ranges |

---

### src/speech.py — Voice to Text

**What it does:** Takes your voice recording and turns it into text using **faster-whisper** (an offline speech recognition AI).

**Important design choice:** We use `task="transcribe"` and NOT `task="translate"`. Why?
- "translate" would convert Hindi speech into English text
- We DON'T want that — we want "दो रोटी", not "two rotis"
- Because our alias database has entries in Hindi script, so we need the original script to match

**Functions:**

| Function | What it does |
|----------|-------------|
| `load_whisper_model()` | Loads the AI model once. It's about 500MB, so we load it once and reuse it |
| `transcribe_audio(path)` | Takes an audio file, returns the text + language + confidence |
| `transcribe_bytes(bytes)` | Takes raw audio from the mic, saves to a temp file, transcribes, deletes the temp file |
| `log_transcript(raw, corrected)` | Saves a record of what Whisper heard vs. what the user corrected (useful for improving accuracy later) |

**VAD filter:** `vad_filter=True` means it skips silent parts of the audio. Makes transcription faster and cleaner.

---

### src/parser.py — AI Food Extraction

**What it does:** Sends the transcript text to an AI and asks: "What foods are mentioned here? How much of each?"

**Why AI is needed here:** The transcript is free text like "दो रोटी और एक कटोरी दाल". We need to break it into structured data. This is a language understanding task that only AI can do well.

**How it works (simplified):**

1. **Build a prompt** — creates a detailed instruction for the AI:
   - "Here's a food transcript in Hindi"
   - "Extract every food item"
   - "Keep the original script (don't translate रोटी to roti)"
   - "Give me JSON"
   - Includes an example of the expected output format

2. **Send to AI** — sends the prompt to Groq (or Gemini if configured)

3. **Validate** — the AI returns JSON text. We check it against our template (ParsedMealResponse). If the JSON is broken, we tell the AI "your output was wrong, try again" — one retry.

4. **Rate limit protection** — if the AI says "too many requests", we wait 5 seconds and try again (up to 2 times)

**Why two AI providers?**
- **Groq** (primary) — free, fast, uses Llama 3.3 model
- **Gemini** (backup) — Google's AI. We originally used this but hit quota limits on the free tier

**The prompt is very specific.** It tells the AI:
- Keep spoken_term in original script (don't translate "रोटी" to "roti")
- Give an english_guess for matching purposes
- Set qty_confidence low if the quantity wasn't actually stated by the user
- Parse Hindi numbers: "दो" = 2, "एक" = 1
- Return ONLY JSON, nothing else

---

### src/matcher.py — 3-Tier Food Matching

**What it does:** Takes each food from the parser (like spoken_term="रोटी", english_guess="roti") and finds its matching entry in our database (code: ROTI).

**Why 3 tiers?** Food can be said in many ways. One method alone won't catch everything.

**Tier 1: Exact Alias Match (fastest, most reliable)**
- Looks up the exact text in aliases.csv
- "रोटी" → found! → ROTI
- Confidence: 100%
- Like looking up a word in a dictionary

**Tier 2: Fuzzy Match (handles typos/variations)**
- If exact match fails, uses fuzzy string comparison
- User says "rotti" (typo) → compared to all known names → "roti" is 95% similar → match!
- Uses RapidFuzz library
- Only accepts matches with 85%+ similarity
- Like asking "does this LOOK like any word I know?"

**Tier 3: Semantic Match (handles meaning)**
- If fuzzy also fails, uses meaning-based matching with AI
- Converts the word into a mathematical vector (a list of numbers that represent meaning)
- Compares it to vectors of all known foods
- User says "steamed rice cake" → meaning is close to "idli" → match!
- Only accepts similarity of 0.75+
- Like asking "does this MEAN the same as any food I know?"

**If all 3 fail:** The food is marked as "unmatched" and shown to the user as unrecognized.

**Embedding cache:** Building the meaning vectors takes time the first time. So they're saved to `data/embeddings_cache/` and reused.

---

### src/servings.py — Quantity to Grams

**What it does:** Converts human quantities like "2 pieces" or "1 bowl" into actual gram weights.

**Why ranges instead of exact numbers?** A roti can weigh 30g to 40g depending on who made it. Saying exactly "35g" would be falsely precise. Ranges are more honest.

**How it works:**
1. Look up the food code + unit in servings.csv
   - ROTI + piece → 1 piece = 30-40g
2. Multiply by quantity
   - 2 pieces → 60-80g

**Special features:**

- **Assumed quantities:** If the AI said qty_confidence < 0.3 (meaning the user didn't actually state a number), the system defaults to 1 serving and flags it as "assumed"

- **Fallback:** If a food/unit combo isn't in servings.csv, defaults to 80-120g per serving

- **Composite dishes:** Some foods are actually combinations:
  - Pav bhaji = pav (60-80g) + bhaji mix (180-220g)
  - Thali = rice + dal + roti + sabzi + curd
  - Masala dosa = dosa + aloo sabzi
  
  These are defined in recipes.csv. When detected, the dish is split into its components and each gets its own nutrition calculation.

---

### src/nutrition.py — The Calculator

**What it does:** Takes gram ranges and calculates nutrient values. This is PURE MATH — no AI involved.

**The formula (for every nutrient):**
```
nutrient_value = (grams × per_100g_value) / 100
```

**Example:**
- Roti weighs 60-80g
- Energy per 100g of roti = 297 kcal (from ifct.csv)
- Energy from roti = (60 × 297 / 100) to (80 × 297 / 100) = 178 to 238 kcal

**Nutrients calculated (11 total):**

| Nutrient | Unit |
|----------|------|
| Energy | kcal |
| Protein | g |
| Carbohydrates | g |
| Sugar | g |
| Total Fat | g |
| Saturated Fat | g |
| Fibre | g |
| Sodium | mg |
| Potassium | mg |
| Calcium | mg |
| Iron | mg |

**Totals:** After computing per-item nutrients, it adds them all up for the full meal total.

---

### app.py — The User Interface

**What it does:** This is the front-end — what you see in the browser. Built with Streamlit (turns Python code into a web app).

**The flow:**
1. Shows the header "NutriVoice AI"
2. Shows the mic button
3. When you record audio:
   - Transcribes it (shows editable text area so you can fix mistakes)
   - Parses with AI
   - Matches each food
   - Expands servings
   - Computes nutrition
   - Shows: nutrient cards + per-item table + warnings

**UI features:**
- Dark theme with gradient colors (purple/pink)
- Energy card highlighted in gold, spans 2 columns
- Editable transcript — fix Whisper's mistakes and the pipeline reruns
- Yellow warning if a quantity was guessed
- Red warning for unrecognized foods
- Loading spinners for each pipeline step

---

## The Data Files

### data/ifct.csv — Nutrition Database (42 foods)

Contains nutrition values per 100 grams for common Indian foods.

| Column | Example (Roti) | Meaning |
|--------|---------------|---------|
| code | ROTI | Unique ID |
| name | Roti, wheat, plain | Human-readable name |
| energy | 297 | Calories per 100g |
| protein | 8.7 | Grams of protein per 100g |
| carb | 50.0 | Carbs per 100g |
| ... | ... | + 8 more nutrients |

Source: Based on IFCT (Indian Food Composition Tables) — official government data.

### data/aliases.csv — Multi-Language Dictionary (127 entries)

Maps the same food in different languages/scripts to one database code:
```
रोटी     → ROTI  (Hindi)
રોટી     → ROTI  (Gujarati)
roti     → ROTI  (English)
rotli    → ROTI  (Gujarati variant)
```

This is how the app handles multiple languages — all roads lead to the same food code.

### data/servings.csv — Portion Sizes (98 entries)

How much a "bowl", "plate", "piece", etc. weighs:
```
RICE_WHITE + plate  → 150-200g
ROTI + piece        → 30-40g
DAL_TOOR + katori   → 80-120g
CHAI + cup          → 100-150g
```

### data/recipes.csv — Composite Dish Breakdown (10 entries)

How multi-item dishes split into components:
```
PAV BHAJI = pav (60-80g) + bhaji (180-220g)
THALI     = rice + dal + roti + sabzi + curd
MASALA DOSA = dosa + aloo sabzi
```

---

## Full Example: What Happens When You Say "दो रोटी और एक कटोरी दाल"

**Step 1 — Voice to text (speech.py):**
- Input: your voice audio
- Output: text = "दो रोटी और एक कटोरी दाल", language = Hindi, confidence = 95%

**Step 2 — AI parsing (parser.py):**
- Input: the Hindi text
- AI returns: 2 food items
  - रोटी: quantity=2, unit=piece, confidence=0.95
  - दाल: quantity=1, unit=katori, confidence=0.90

**Step 3 — Matching (matcher.py):**
- "रोटी" → exact alias match → ROTI (100% confidence)
- "दाल" → exact alias match → DAL_TOOR (100% confidence)

**Step 4 — Serving expansion (servings.py):**
- ROTI + 2 pieces → 2 × (30-40g) = 60-80g
- DAL_TOOR + 1 katori → 1 × (80-120g) = 80-120g

**Step 5 — Nutrition calculation (nutrition.py):**
- Roti (60-80g): Energy = 178-238 kcal, Protein = 5.2-7.0g
- Dal (80-120g): Energy = 102-154 kcal, Protein = 5.8-8.6g
- TOTAL: Energy = 280-392 kcal, Protein = 11-16g

**Step 6 — Display (app.py):**
- Shows nutrient cards with ranges
- Shows per-item table
- No warnings (quantities were stated clearly)

---

## Why These Design Choices?

| Decision | Simple Explanation |
|----------|-------------------|
| AI only parses, never calculates | If you ask ChatGPT "calories in roti?" it might make up a number. Our numbers come from verified government data. |
| Ranges not exact numbers | A roti isn't always exactly 35g. 30-40g is more honest. |
| Keep native script | If we translated "रोटी" to "roti", we'd lose the ability to match Hindi directly. |
| 3-tier matching | One method can't catch everything. Exact catches known words, fuzzy catches typos, semantic catches paraphrases. |
| Local CSV data | External nutrition APIs would do the matching for us (defeating the purpose) and don't cover Indian food well. |
| Groq over Gemini | Gemini's free tier ran out of quota. Groq is free with generous limits. |

---

## Python Packages Used

| Package | What it does in simple terms |
|---------|------------------------------|
| faster-whisper | Converts voice to text (runs offline on your computer) |
| groq | Talks to Groq's AI service |
| google-genai | Talks to Google's Gemini AI (backup) |
| rapidfuzz | Compares how similar two words look (for fuzzy matching) |
| sentence-transformers | Converts words to meaning-vectors (for semantic matching) |
| pandas | Reads and works with CSV files |
| pydantic | Validates data shapes (catches bad data early) |
| numpy | Math operations (cosine similarity) |
| streamlit | Turns this Python script into a web app |
| python-dotenv | Reads the .env file |
