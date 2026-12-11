# ============================================================
# Module 18 - Building AI Apps with Streamlit
# 18.7 Exercise 1
# ------------------------------------------------------------
# Build a Model Comparison Streamlit app: the user types a prompt, the
# app calls two models simultaneously (using asyncio.gather in a
# thread), and displays responses side by side with latency and token
# counts.
# ------------------------------------------------------------
# Jalankan: streamlit run "18.7 Exercise 1.py"
# ============================================================

import os, time, asyncio
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Model Comparison", page_icon="⚖️", layout="wide")
st.title("⚖️ Model Comparison")

MODELS = ["openai/gpt-4o-mini", "openai/gpt-4o", "openai/gpt-4.1-mini", "openai/gpt-4.1-nano"]


@st.cache_resource
def get_client() -> OpenAI:
    # Inisialisasi OpenAI client menggunakan OpenRouter
    openai_client = OpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )
    return openai_client


def call_model(model: str, prompt: str) -> dict:
    start = time.perf_counter()
    usage = None
    try:
        response = get_client().chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        answer, error, usage = response.choices[0].message.content, None, response.usage
    except Exception as e:
        answer, error = "", str(e)
    return {
        "model": model,
        "answer": answer,
        "error": error,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        "input_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
    }


async def compare(model_a: str, model_b: str, prompt: str) -> list[dict]:
    # client sync → jalankan di thread, lalu gabungkan dengan asyncio.gather
    return await asyncio.gather(
        asyncio.to_thread(call_model, model_a, prompt),
        asyncio.to_thread(call_model, model_b, prompt),
    )


with st.sidebar:
    st.header("Models")
    model_a = st.selectbox("Model A", MODELS, index=0)
    model_b = st.selectbox("Model B", MODELS, index=1)

prompt = st.text_area("Prompt", placeholder="Jelaskan apa itu RAG dalam 3 kalimat.", height=120)

if st.button("Compare", type="primary", disabled=not prompt.strip()):
    with st.spinner("Memanggil kedua model secara bersamaan..."):
        t0 = time.perf_counter()
        results = asyncio.run(compare(model_a, model_b, prompt))
        total_ms = (time.perf_counter() - t0) * 1000

    st.caption(f"Total waktu (paralel): {total_ms:.0f} ms")
    cols = st.columns(2)
    for col, r in zip(cols, results):
        with col:
            st.subheader(r["model"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Latency", f"{r['latency_ms']:.0f} ms")
            m2.metric("Input tokens", r["input_tokens"])
            m3.metric("Output tokens", r["output_tokens"])
            if r["error"]:
                st.error(r["error"])
            else:
                st.markdown(r["answer"])
