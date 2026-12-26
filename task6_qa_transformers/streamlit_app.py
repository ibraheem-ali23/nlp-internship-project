"""
streamlit_app.py — BONUS: Interactive UI for Task 6.

Run with:
    streamlit run streamlit_app.py

Lets the user paste a passage + a question, pick a base model, and see the
extracted answer span plus confidence score. Also supports side-by-side
model comparison.
"""

import streamlit as st

from qa_system import COMPARISON_MODELS, DEFAULT_MODEL, QASystem

SINGLE_MODELS = {"DistilBERT (SQuAD v1.1, default)": DEFAULT_MODEL,
                 **{f"{label} (SQuAD 2.0)": name for label, name in COMPARISON_MODELS.items()}}


@st.cache_resource(show_spinner=False)
def load_model(model_name: str) -> QASystem:
    """Load each checkpoint once per server instead of once per question."""
    return QASystem(model_name)


st.set_page_config(page_title="Transformer QA — Task 6", page_icon="❓", layout="centered")

st.title("❓ Question Answering with Transformers")
st.caption("Task 6 — Extractive QA using HuggingFace pre-trained models (BERT / DistilBERT / RoBERTa / ALBERT)")

context = st.text_area(
    "Context passage",
    height=200,
    placeholder="Paste the passage / context here...",
)
question = st.text_input("Question", placeholder="Ask a question about the passage above...")

mode = st.radio("Mode", ["Single model", "Compare all models (BONUS)"], horizontal=True)

if mode == "Single model":
    model_label = st.selectbox("Base model", list(SINGLE_MODELS))
    model_name = SINGLE_MODELS[model_label]
else:
    model_name = None

if st.button("Get Answer", type="primary"):
    if not context.strip() or not question.strip():
        st.warning("Please provide both a context passage and a question.")
    else:
        with st.spinner("Running model(s)... first run downloads weights, please wait."):
            if mode == "Single model":
                result = load_model(model_name).answer(context, question)
                st.success(f"**Answer:** {result['answer']}")
                st.metric("Confidence score", f"{result['score']:.4f}")
            else:
                cols = st.columns(len(COMPARISON_MODELS))
                for col, (label, name) in zip(cols, COMPARISON_MODELS.items()):
                    with col:
                        st.markdown(f"**{label}**")
                        try:
                            result = load_model(name).answer(context, question)
                            st.write(result["answer"])
                            st.caption(f"score: {result['score']:.3f}")
                        except Exception as exc:
                            st.error(f"Failed: {exc}")

st.divider()
st.caption("Tip: try one of the sample passages in `data/sample_qa.json` for a quick demo.")
