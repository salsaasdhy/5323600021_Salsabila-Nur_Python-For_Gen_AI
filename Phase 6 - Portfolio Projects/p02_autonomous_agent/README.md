# Project 02 - Autonomous AI Agent

LangGraph ReAct agent · tools (calculator, python_repl, web_search, get_datetime, save_note) · FastAPI + SSE · Streamlit

```
p02_autonomous_agent/
  backend/
    main.py    ← FastAPI app
    agent.py   ← LangGraph ReAct agent
    tools.py   ← Tool implementations
  frontend/
    app.py     ← Streamlit UI
```

Catatan: LLM memakai OpenAI client yang diarahkan ke OpenRouter. Tool calling memakai
`tools=TOOL_SCHEMAS` (format OpenAI), lalu `tool_calls` diubah ke blok `tool_use`/`tool_result`
yang sama dengan modul, jadi graph, `main.py` dan frontend tidak berubah.

## Running P02
```bash
cd p02_autonomous_agent
# .env berisi OPENROUTER_KEY=...
pip install -r requirements.txt

# Terminal 1 - start the backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 - start the frontend
streamlit run frontend/app.py

# Frontend: http://localhost:8501
# API docs: http://localhost:8000/docs
```
