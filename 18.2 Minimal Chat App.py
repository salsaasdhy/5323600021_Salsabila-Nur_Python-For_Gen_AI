# ============================================================
# Module 18 - Building AI Apps with Streamlit
# 18.2 Minimal Chat App
# ------------------------------------------------------------
# Jalankan: streamlit run "18.2 Minimal Chat App.py"
# ============================================================

# chat_app.py
import streamlit as st
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")


# ── Client (cached - created once per server process) ─────────────────────────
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


# ── Session state initialisation ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": str, "content": str}

# ── Sidebar settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    model = st.selectbox(
        "Model",
        ["openai/gpt-4o-mini", "openai/gpt-4o"],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

openai_client = get_client()

# ── Render existing messages ──────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle new user input ─────────────────────────────────────────────────────
if user_input := st.chat_input("Type a message..."):
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream assistant response
    with st.chat_message("assistant"):
        stream = openai_client.chat.completions.create(
            model=model,
            max_tokens=int(max_tokens),
            temperature=temperature,
            messages=[{"role": "system", "content": system_prompt}] + st.session_state.messages,
            stream=True,
        )
        response_text = st.write_stream(
            chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices
        )

    st.session_state.messages.append({"role": "assistant", "content": response_text})
