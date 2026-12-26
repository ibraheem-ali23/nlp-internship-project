"""
streamlit_app.py — BONUS: Chat UI for the RAG talent search engine.

Run with:
    streamlit run streamlit_app.py

Lets a recruiter chat with the resume database in natural language and see the
retrieved candidates, the fit assessment of each one with its resume evidence,
and a representation check for the current result set. The active evaluation
mode (LLM or demo fallback) is always visible.
"""

import streamlit as st

from rag_search import MODE_LLM, PROVIDER_CHOICES, TalentSearchEngine

FIT_ICONS = {"strong": "🟢", "partial": "🟡", "weak": "🔴", "not_evaluated": "⚪"}


def format_candidate(candidate: dict) -> str:
    assessment = candidate["assessment"]
    lines = [
        f"**{candidate['name']}** — {candidate['title']}  ",
        f"_{candidate['source_file']}_ · cosine similarity: {candidate['similarity_score']:.3f}  ",
        f"{FIT_ICONS[assessment['fit']]} **{assessment['fit'].replace('_', ' ')}** — {assessment['explanation']}",
    ]
    lines += [f"> {quote}" for quote in assessment["evidence"]]
    if assessment["unverified_quotes"]:
        lines.append(f"⚠️ {len(assessment['unverified_quotes'])} quote(s) were not found in the resume and are hidden.")
    return "\n\n".join(lines)


st.set_page_config(page_title="Talent Search — Task 8", page_icon="🧑‍💼", layout="wide")
st.title("🧑‍💼 RAG-Powered Talent Search Engine")
st.caption("Task 8 — Chat with your resume database using semantic search + LLM evaluation")

with st.sidebar:
    st.subheader("Settings")
    provider = st.selectbox("LLM Provider", PROVIDER_CHOICES, index=0)
    top_k = st.slider("Top-K candidates", min_value=1, max_value=6, value=3)

if "engine" not in st.session_state or st.session_state.get("provider") != provider:
    with st.spinner("Loading resume vector store..."):
        st.session_state.engine = TalentSearchEngine(llm_provider=provider)
        st.session_state.provider = provider

evaluation = st.session_state.engine.evaluation_info
if evaluation["mode"] == MODE_LLM:
    st.success(f"Mode: {evaluation['label']} ({evaluation['provider']} · {evaluation['model']})")
else:
    st.warning(f"Mode: {evaluation['label']}. Add a key to `.env` (see `.env.example`) to enable it.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for role, content in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(content)

query = st.chat_input("Ask about candidates, e.g. 'Who has RAG and LangChain experience?'")

if query:
    st.session_state.chat_history.append(("user", query))
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching resumes and generating evaluation..."):
                result = st.session_state.engine.search(query, top_k=top_k)
        except Exception as exc:  # e.g. an invalid key or a provider outage
            st.error(f"The search failed: {exc}")
            st.stop()

        answer = "\n\n---\n\n".join(format_candidate(c) for c in result["candidates"])
        st.markdown(answer)

        report = result["bias_check"]
        with st.expander("⚖️ Representation Check (BONUS)"):
            st.warning(report["disclaimer"])
            if report["is_flagged"]:
                for flag in report["flags"]:
                    st.write(f"🚩 {flag}")
            else:
                st.write("No representation skew flagged for this result set.")

        st.session_state.chat_history.append(("assistant", answer))
