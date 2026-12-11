# ============================================================
# Module 18 - Building AI Apps with Streamlit
# 18.7 Exercise 3
# ------------------------------------------------------------
# Build an Image Q&A app: user uploads a PNG/JPG, the app sends it to
# the model with a text question using base64 encoding, and shows the
# response.
# ------------------------------------------------------------
# Jalankan: streamlit run "18.7 Exercise 3.py"
# ============================================================

import os, base64
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Image Q&A", page_icon="🖼️", layout="wide")
st.title("🖼️ Image Q&A")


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


openai_client = get_client()  # gpt-4o-mini mendukung input gambar

uploaded = st.file_uploader("Upload gambar (PNG/JPG)", type=["png", "jpg", "jpeg"])
col_img, col_qa = st.columns([1, 1])

if uploaded:
    image_bytes = uploaded.getvalue()
    media_type = "image/png" if uploaded.name.lower().endswith(".png") else "image/jpeg"
    b64 = base64.b64encode(image_bytes).decode("utf-8")

    with col_img:
        st.image(image_bytes, caption=uploaded.name, use_container_width=True)

    with col_qa:
        question = st.text_input("Pertanyaan tentang gambar", value="Describe this image in detail.")
        if st.button("Ask", type="primary") and question.strip():
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
                ],
            }]
            stream = openai_client.chat.completions.create(
                model="openai/gpt-4o-mini",
                max_tokens=1024,
                messages=messages,
                stream=True,
            )
            st.write_stream(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
else:
    st.info("Upload gambar untuk mulai.")
