# utils/clients.py
import os
import streamlit as st
from openai import OpenAI


@st.cache_resource
def get_openai_client() -> OpenAI:
    # Inisialisasi OpenAI client menggunakan OpenRouter (chat + embedding)
    openai_client = OpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )
    return openai_client
