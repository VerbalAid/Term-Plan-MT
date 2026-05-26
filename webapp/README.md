# MedDRA lookup webapp

FastAPI app for interactive French→English MedDRA concept lookup (Neo4j + optional OpenRouter in-context help).

| Path | Role |
|------|------|
| `main.py` | Routes, health checks (`/api/health`, `/api/live`) |
| `lookup.py` | Graph + fuzzy + semantic search |
| `graph.py` | `TermGraph` runtime API (shared logic with `pipeline.py`) |
| `auth.py` | Secret-link gate + session password |
| `context_llm.py` | OpenRouter in-context explanations |
| `static/` | Login and lookup UI |
| `Dockerfile`, `start.sh` | Render Docker container |
| [`DEPLOY.md`](DEPLOY.md) | Render, Aura, secrets |

Run locally (Neo4j required):

```bash
export PYTHONPATH=.
cp webapp/.env.example webapp/.env   # edit NEO4J_* and optional LLM_*
python -m uvicorn webapp.main:app --reload --port 8000
```
