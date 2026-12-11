# pages/2_RAG.py  (tambahan: isi tidak ada di modul)
import streamlit as st
from components.chat import render_messages, init_session
from components.sidebar import render_sidebar
from utils.clients import get_openai_client
from utils.rag import add_text, retrieve

st.title("📚 RAG")
init_session("rag_messages")
render_sidebar("rag_messages")

text = st.text_area("Tempel teks dokumen di sini, lalu klik Index")
if st.button("Index") and text.strip():
    st.success(f"{add_text(text)} chunk di-index")

render_messages(st.session_state.rag_messages)
if q := st.chat_input("Tanya tentang dokumen..."):
    st.session_state.rag_messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    context = "\n\n---\n\n".join(retrieve(q)) or "No documents indexed yet."
    with st.chat_message("assistant"):
        stream = get_openai_client().chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[
                {"role": "system", "content": f"Answer using ONLY this context:\n{context}"},
                {"role": "user", "content": q},
            ],
            stream=True,
        )
        answer = st.write_stream(c.choices[0].delta.content or "" for c in stream if c.choices)
    st.session_state.rag_messages.append({"role": "assistant", "content": answer})
