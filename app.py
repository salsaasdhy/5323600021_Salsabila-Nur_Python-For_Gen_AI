# app.py ← entry point (Home page)  (tambahan: isi tidak ada di modul)
# Jalankan dari folder my_ai_app:  streamlit run app.py
import streamlit as st

st.set_page_config(page_title="My AI App", page_icon="🤖")
st.title("🤖 My AI App")
st.write("Pilih halaman di sidebar: **Chat**, **RAG**, atau **Evaluation**.")
