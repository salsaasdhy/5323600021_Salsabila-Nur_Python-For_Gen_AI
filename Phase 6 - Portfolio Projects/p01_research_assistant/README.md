# Project 01 - AI Research Assistant

RAG over uploaded documents · Jawaban dengan sitasi [Source N] · Streamlit UI

```
p01_research_assistant/
  app.py            ← Streamlit entry point
  src/
    ingestion.py    ← PDF/text loading and chunking
    indexer.py      ← ChromaDB index management
    retriever.py    ← Semantic search
    generator.py    ← RAG prompt + LLM (OpenRouter)
    citations.py    ← Citation extraction and formatting
  data/chroma_db/   ← Persistent vector store (auto-created)
```

## Running P01
```bash
cd p01_research_assistant
# .env berisi OPENROUTER_KEY=... (salin dari .env.example)
pip install -r requirements.txt
streamlit run app.py
# Buka http://localhost:8501 → upload PDF → tanya → dapat jawaban bersitasi
```
