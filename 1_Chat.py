# pages/1_Chat.py  (tambahan: isi tidak ada di modul)
import streamlit as st
from components.chat import render_messages, init_session
from components.sidebar import render_sidebar
from utils.clients import get_openai_client

st.title("💬 Chat")
init_session("chat_messages")
render_sidebar("chat_messages")
render_messages(st.session_state.chat_messages)

if prompt := st.chat_input("Type a message..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        stream = get_openai_client().chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=st.session_state.chat_messages,
            stream=True,
        )
        answer = st.write_stream(c.choices[0].delta.content or "" for c in stream if c.choices)
    st.session_state.chat_messages.append({"role": "assistant", "content": answer})
