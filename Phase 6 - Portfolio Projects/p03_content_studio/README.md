# Project 03 - Multi-Agent Content Studio

CrewAI pipeline: Researcher → Writer → Editor → SEO · FastAPI job queue + SSE · Streamlit UI

```
p03_content_studio/
  backend/
    main.py   ← FastAPI app with job queue
    crew.py   ← CrewAI agents, tasks, crew (LLM via OpenRouter)
    tools.py  ← Custom CrewAI tools
    jobs.py   ← Async job manager
  frontend/
    app.py    ← Streamlit UI
```

## Running P03
```bash
cd p03_content_studio
# .env berisi OPENROUTER_KEY=...
pip install -r requirements.txt

# Terminal 1 - backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 - frontend
streamlit run frontend/app.py

# Buka http://localhost:8501 → isi content brief → klik Generate Article
```
