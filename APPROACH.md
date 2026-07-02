# SHL Conversational Recommender — Approach Summary

**Problem:** Build a stateless FastAPI agent that recommends SHL Individual Test Solutions from a fixed catalog via `POST /chat`, supporting clarification, refinement, comparison, and refusal — with strict JSON output and zero hallucinated assessments.

---

## 1. Architecture and Design Choices

- **Stateless API:** Every `/chat` call receives the full message history; there is no server-side session. Search state is re-derived each turn from all user and assistant messages.

- **Modular pipeline:** `catalog.py` → `state.py` → `retrieval.py` → `agent.py` → `app.py`  
  (load/filter → intent extraction → BM25 → reply + index selection → FastAPI)

- **BM25 over embeddings:** The catalog has ~370 items after filtering. Queries are dominated by exact terms (Java, OPQ32r, HIPAA, DSI). Lexical search is free, deterministic, and needs no vector DB.

- **Two-model Groq split:**
  - `llama-3.1-8b-instant` — fast per-turn state extraction (JSON)
  - `llama-3.3-70b-versatile` — user-facing reply and candidate selection

- **Anti-hallucination:** The LLM never writes names or URLs. It returns `selected_indices` into a BM25 candidate list; `name`, `url`, and `test_type` are looked up from catalog metadata.

- **Catalog scope:** JSON from the SHL product feed, cached locally in `data/shl_catalog.json`. Pre-packaged Job Solutions are excluded via a name heuristic (names ending in `" Solution"`).

- **Rule guardrails:** Deterministic regex rules are merged with LLM-extracted state so the fast model cannot downgrade specific hiring queries (e.g. “Java developer”) to vague clarification.

---

## 2. Retrieval Setup

| Component | Detail |
|-----------|--------|
| Engine | `rank_bm25` BM25Okapi |
| Document fields | `name` (3×), `keys` (2×), `job_levels`, `description` — title matches outweigh generic description terms |
| Tokenization | Lowercase alphanumeric tokens; English stopwords and hiring filler removed; tokens ≤ 2 chars dropped |
| Query | `state.search_query` from full conversation, doubled for emphasis; optional boosts for personality (OPQ32r), aptitude (Verify), situational (Graduate Scenarios) |
| Cutoff | Candidates must score ≥ **68%** of the top BM25 hit |
| Rerank | +1.5 per query-token overlap in assessment **name** |
| Pool size | Up to 40 candidates passed to the selector |

**Example fix:** ExpressJS matched the word “reliability” in its description for a chemical-plant safety query. Name-weighting + stopwords + relative cutoff removed it from the candidate pool.

---

## 3. Prompt Design

### State prompt (8b, every turn)

Outputs strict JSON:

```json
{
  "intent": "clarify|recommend|compare|refuse|acknowledge",
  "ready_to_recommend": true,
  "search_query": "space-separated terms from full conversation",
  "wants_personality": false,
  "wants_aptitude": false,
  "wants_technical": false,
  "wants_situational": false,
  "compare_targets": [],
  "is_off_topic": false,
  "should_end": false,
  "exploratory_only": false
}
```

Key rules: vague first messages → clarify with empty recommendations; specific role/skills → recommend; compare when two names are given; refuse off-topic (legal advice, prompt injection).

### Selection prompt (70b)

Receives intent flags, full conversation, and numbered candidate metadata. Returns:

```json
{
  "reply": "string",
  "selected_indices": [0, 2, 4],
  "end_of_conversation": false
}
```

Instructed to **not pad** to 8–10 items and to exclude off-topic matches.

### Compare prompt (70b)

Separate path when the user names two assessments. Comparison text comes only from provided metadata; `recommendations` stay empty.

### Refuse path

Legal/compliance questions (e.g. C7 turn 3) and off-topic requests get a polite scope decline with empty recommendations.

---

## 4. Evaluation Method

- **Primary metric:** **Recall@10** per conversation turn — fraction of gold-standard catalog URLs found in the top-10 recommendations (matched by URL path).

- **Harness:** `run_eval.py` replays C1–C10 sample markdown traces against a live `/chat` endpoint, accumulating full message history statelessly each turn.

- **Skipped turns:** Clarification-only, compare-only, and legal-refusal turns with no expected recommendations are excluded from recall scoring.

- **Manual spot-checks:** Reply quality against sample conversations — hybrid battery explanations (C7), safety-first personality focus (C6), exploratory-before-shortlist (C2).

```bash
python run_eval.py --base-url http://localhost:8000
```

---

## 5. What Did Not Work

| Issue | What we tried | Outcome |
|-------|---------------|---------|
| HTML scraping of shl.com | BeautifulSoup on live catalog pages | Failed — JS-rendered content |
| LLM outputs assessment names directly | Single-model planner | Occasional name/URL mismatches |
| Naive BM25 (`score > 0`, no stopwords) | Default tokenization | Noise in pool (e.g. ExpressJS via “reliability”) |
| Padding fallbacks | First 8 candidates when Groq failed | Irrelevant items in shortlists |
| Fast model under-extracts | 8b alone decides clarify vs recommend | Specific queries wrongly clarified; fixed with `merge_with_rules()` |
| Multi-item hybrid batteries | C7 “go with the hybrid” | Still under-selects (HIPAA only vs 5-item battery) — ongoing tuning |

---

## 6. How Improvement Was Measured

**Before retrieval fix (plant-operator query):**
- ExpressJS appeared in top recommendations
- Generic description token matches polluted the pool

**After stopwords + 68% cutoff + name-weighting:**
- Top pool: DSI, Safety & Dependability 8.0, Workplace Health and Safety
- Aligned with C6 gold set

**Other checks:**
- **Schema compliance:** All `/chat` responses validated via Pydantic (`reply`, `recommendations[]`, `end_of_conversation`)
- **Behavioral probes:** Vague “I need an assessment” → empty recommendations; specific role queries → 3–8 catalog items
- **Automated baseline:** `run_eval.py` reports per-conversation and mean Recall@10 for comparison after each retrieval or prompt change

---

## 7. Stack and Run

| Layer | Choice |
|-------|--------|
| API | FastAPI + uvicorn |
| LLM | Groq API (free tier) |
| Retrieval | rank-bm25 |
| HTTP | httpx |
| Config | python-dotenv |

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Catalog: 370 individual test items loaded on startup from `data/shl_catalog.json`.

---

## 8. Open Risks / Next Steps

1. **Individual vs Job Solution filter** — name heuristic only; spot-check against live SHL catalog.
2. **C7 hybrid battery** — need explicit “hybrid” state + multi-category retrieval (K tests + Spanish-capable P tests).
3. **Latency** — compare + recommend can trigger 3 Groq calls; trim to one model if over 30s budget.
4. **Official eval traces** — adjust `run_eval.py` field parsing once official trace zip structure is confirmed.
