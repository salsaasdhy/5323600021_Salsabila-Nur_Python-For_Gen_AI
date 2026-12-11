# components/sidebar.py  (tambahan: isi tidak ada di modul)
import streamlit as st


def render_sidebar(key: str = "messages") -> None:
    """Shared sidebar component."""
    with st.sidebar:
        st.caption("Model: openai/gpt-4o-mini (OpenRouter)")
        if st.button("Clear conversation", key=f"clear_{key}"):
            st.session_state[key] = []
            st.rerun()
