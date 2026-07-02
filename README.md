# SHL Conversational Recommender (BM25 + Groq + FastAPI)

Stateless API for the SHL AI Intern take-home assignment.

## Architecture

| Module | Role |
|--------|------|
| `catalog.py` | Load/normalize/filter SHL JSON catalog (individual tests only) |
| `retrieval.py` | BM25 lexical search over catalog metadata |
| `state.py` | Re-derive search state from full message history (`llama-3.1-8b-instant`) |
| `agent.py` | Orchestrate clarify/recommend/compare; index-based selection (`llama-3.3-70b-versatile`) |
| `app.py` | FastAPI `/health` and `/chat` endpoints |
| `run_eval.py` | Recall@10 skeleton against sample conversations |

**Anti-hallucination:** the LLM picks candidate **indices** only; `name`/`url`/`test_type` are looked up from retrieval results.

**Individual vs job solutions:** name heuristic (`* Solution`) — sanity-check against live SHL catalog.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:

```env
GROQ_API_KEY=your_groq_key_here
GROQ_FAST_MODEL=llama-3.1-8b-instant
GROQ_STRONG_MODEL=llama-3.3-70b-versatile
```

Get a free key at https://console.groq.com

## Run

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs

## Test

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"I need an assessment\"}]}"
```

Turn 1 vague query → clarification, `recommendations: []` (expected).

```bash
curl -X POST http://localhost:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Mid-level Java developer with stakeholder communication needs\"}]}"
```

## Evaluation

```bash
python run_eval.py --base-url http://localhost:8000
```

## Latency note

A compare + recommend turn can trigger 3 Groq calls (state + reply + compare). Trim to a single model if you hit the 30s budget.
