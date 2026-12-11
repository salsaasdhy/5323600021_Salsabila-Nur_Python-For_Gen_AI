# ============================================================
# Module 18 - Building AI Apps with Streamlit
# 18.7 Exercise 2
# ------------------------------------------------------------
# Add conversation export to the basic chat app: a sidebar button that
# serialises st.session_state.messages to JSON and offers it as a
# download via st.download_button.
# ------------------------------------------------------------
# Jalankan: streamlit run "18.7 Exercise 2.py"
# ============================================================

import os, json, time
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")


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


openai_client = get_client()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    system_prompt = st.text_area("System prompt", value="You are a helpful and concise AI assistant.", height=100)
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    # ── Export percakapan ke JSON ──
    st.divider()
    st.header("Export")
    export_data = {
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system_prompt": system_prompt,
        "message_count": len(st.session_state.messages),
        "messages": st.session_state.messages,
    }
    st.download_button(
        "⬇️ Download conversation (.json)",
        data=json.dumps(export_data, indent=2, ensure_ascii=False),
        file_name=f"conversation_{time.strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        disabled=not st.session_state.messages,
        use_container_width=True,
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    with st.chat_message("assistant"):
        stream = openai_client.chat.completions.create(
            model="openai/gpt-4o-mini",
            max_tokens=1024,
            messages=[{"role": "system", "content": system_prompt}] + st.session_state.messages,
            stream=True,
        )
        response_text = st.write_stream(
            chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices
        )
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    st.rerun()  # rerun supaya tombol download langsung berisi pesan terbaru
