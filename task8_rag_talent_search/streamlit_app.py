"""
streamlit_app.py — BONUS: Chat UI for the RAG talent search engine.

Run with:
    streamlit run streamlit_app.py

Lets a recruiter chat with the resume database in natural language and see
retrieved candidates, the LLM-generated fit explanation, and a bias/
representation check for the current result set.
"""

import streamlit as st

from rag_search import TalentSearchEngine

st.set_page_config(page_title="Talent Search — Task 8", page_icon="🧑‍💼", layout="wide")
st.title("🧑‍💼 RAG-Powered Talent Search Engine")
st.caption("Task 8 — Chat with your resume database using semantic search + LLM evaluation")

with st.sidebar:
    st.subheader("Settings")
    provider = st.selectbox("LLM Provider", ["openai", "gemini"], index=0)
    top_k = st.slider("Top-K candidates", min_value=1, max_value=6, value=3)
    st.caption(
        "Set `OPENAI_API_KEY` or `GOOGLE_API_KEY` as an environment variable "
        "to enable full LLM-based fit explanations. Without a key, the app "
        "falls back to an extractive summary."
    )

if "engine" not in st.session_state or st.session_state.get("provider") != provider:
    with st.spinner("Loading resume vector store..."):
        st.session_state.engine = TalentSearchEngine(llm_provider=provider)
        st.session_state.provider = provider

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
        with st.spinner("Searching resumes and generating evaluation..."):
            result = st.session_state.engine.search(query, top_k=top_k)

        st.markdown("**Top Candidates**")
        for c in result["candidates"]:
            st.markdown(f"- **{c['name']}** — {c['title']}  \n"
                        f"  _{c['source_file']}_ · similarity distance: {c['similarity_score']:.3f}")

        st.markdown("**LLM Fit Explanation**")
        st.info(result["llm_explanation"])

        bias = result["bias_check"]
        with st.expander("⚖️ Bias / Representation Check (BONUS)"):
            st.warning(bias["disclaimer"])
            if bias["is_flagged"]:
                for flag in bias["flags"]:
                    st.write(f"🚩 {flag}")
            else:
                st.write("No representation skew flagged for this result set.")

        response_text = result["llm_explanation"]
        st.session_state.chat_history.append(("assistant", response_text))
