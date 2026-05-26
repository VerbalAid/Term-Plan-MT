# Deploying the MedDRA lookup webapp (Render)

## Access gate (optional)

By default the site is **public** (no secret link / password).

If you *want* the old “unlisted link + password” behavior, set:

- `WEBAPP_ACCESS_GATE=1`
- `WEBAPP_LINK_KEY=...`
- `WEBAPP_PASSWORD=...`

Generate secrets locally (from repository root):

```bash
python webapp/generate_secrets.py
```

## Render

1. **Runtime:** Docker  
2. **Dockerfile path:** `webapp/Dockerfile`  
3. **Root directory:** empty (repository root)  
4. **Build / Start commands:** empty  
5. **Health check:** `/api/health`

Blueprint: [`render.yaml`](../render.yaml) at repo root. **Manual Deploy → Clear build cache & deploy**

### Slow first load for visitors?

| Cause | Fix |
|-------|-----|
| Render **free** tier sleeps after ~15 min idle | Upgrade to **Starter** ($7/mo), or ping `/api/live` every 14 min (e.g. UptimeRobot) |
| Neo4j Aura **paused** | Resume in [Aura console](https://console.neo4j.io) before sharing the link |
| MedDRA cache loads on first search | Set `PREWARM_GRAPH=true` (in `render.yaml`); redeploy — startup loads cache before traffic |
| Cold Docker start | Slim Render deps (no PyTorch in `requirements-render.txt`); redeploy with **Clear build cache** |

After deploy, wait until **Logs** show `French cache ready`, then share the `?k=…` link.

## Environment variables

| Key | Required | Notes |
|-----|----------|--------|
| `WEBAPP_ACCESS_GATE` | No | Set to `1` to enable secret-link + password gate |
| `WEBAPP_LINK_KEY` | Only if gate enabled | ≥24 chars; use `generate_secrets.py` |
| `WEBAPP_PASSWORD` | Only if gate enabled | ≥16 chars, letters + digits |
| `NEO4J_URI` | **Yes** | Aura: `neo4j+s://xxxx.databases.neo4j.io` — **never** `localhost` on cloud |
| `NEO4J_USER` | Yes | `neo4j` |
| `NEO4J_PASS` | Yes | Aura password |
| `LLM_API_KEY` | No | OpenRouter, for **In context** |
| `LLM_MODEL_NAME` | No | Default `openrouter/free` |

## Load MedDRA into Aura (once)

```bash
export NEO4J_URI='neo4j+s://YOUR-ID.databases.neo4j.io'
export NEO4J_USER=neo4j
export NEO4J_PASS='your-aura-password'
PYTHONPATH=. python data/build_graph.py
```

## Licence

Share link + password only with people covered by your MedDRA academic licence. Do not post the URL on public pages.
