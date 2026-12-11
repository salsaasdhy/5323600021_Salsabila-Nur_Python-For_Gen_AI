# pages/3_Evaluation.py  (tambahan: isi tidak ada di modul)
import json
import streamlit as st
from utils.clients import get_openai_client

st.title("🧪 Evaluation")
question = st.text_input("Question")
answer = st.text_area("Answer to evaluate")
if st.button("Evaluate") and question and answer:
    response = get_openai_client().chat.completions.create(
        model="openai/gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}'},
            {"role": "user", "content": f"Question: {question}\n\nAnswer: {answer}"},
        ],
    )
    raw = response.choices[0].message.content
    try:
        data = json.loads(raw)
        st.metric("Relevance score", f"{float(data['score']):.2f}")
        st.caption(data.get("reason", ""))
    except (json.JSONDecodeError, KeyError, ValueError):
        st.write(raw)
