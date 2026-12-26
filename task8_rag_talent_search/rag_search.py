"""
rag_search.py — Task 8: RAG-Powered Talent Search Engine (Industry Level)

Pipeline:
    1. Embed the recruiter's natural-language query.
    2. Retrieve a wide pool of resume chunks from the FAISS vector DB, group
       them by resume, and keep the top-K *distinct* candidates.
    3. Pass those resumes to an LLM (OpenAI by default; Gemini optional) to
       generate a text summary explaining *why* each candidate fits the query
       (the required "LLM-Based Evaluation" constraint).
    4. BONUS: run a bias/representation check across the retrieved set.

If no LLM API key is configured, `explain_fit()` gracefully falls back to a
transparent, template-based extractive summary so the rest of the pipeline
(retrieval, ranking, bias check) still runs end-to-end for demo purposes.
"""

import os
from typing import Dict, List, Optional

from bias_check import check_representation_skew
from ingest import load_vector_store


INITIAL_POOL_PER_CANDIDATE = 5  # chunks fetched per requested candidate before grouping
MAX_CHUNKS_PER_CANDIDATE = 4    # best-matching chunks of one resume passed to the LLM


class TalentSearchEngine:
    """Semantic resume search with LLM-generated fit explanations."""

    def __init__(self, llm_provider: str = "openai", model_name: Optional[str] = None, vector_store=None):
        """
        Args:
            llm_provider: "openai" or "gemini". Falls back to a template-based
                          explanation automatically if no API key is set.
            model_name: override the default chat model for the chosen provider.
            vector_store: a prebuilt FAISS store; loaded from disk by default.
        """
        self.llm_provider = llm_provider
        self.model_name = model_name or ("gpt-4o-mini" if llm_provider == "openai" else "gemini-1.5-flash")
        self.vector_store = vector_store if vector_store is not None else load_vector_store()

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """Return the `top_k` best distinct resumes, each ranked by its best-matching chunk."""
        total_chunks = self.vector_store.index.ntotal
        pool = min(top_k * INITIAL_POOL_PER_CANDIDATE, total_chunks)
        while True:
            chunks_by_resume: Dict[str, List] = {}
            for doc, distance in self.vector_store.similarity_search_with_score(query, k=pool):
                chunks_by_resume.setdefault(doc.metadata["candidate_file"], []).append((doc, float(distance)))
            if len(chunks_by_resume) >= top_k or pool >= total_chunks:
                break
            pool = min(pool * 2, total_chunks)  # a few long resumes filled the pool: look further

        ranked = sorted(chunks_by_resume.items(), key=lambda item: min(distance for _, distance in item[1]))
        return [self._to_candidate(source_file, chunks) for source_file, chunks in ranked[:top_k]]

    @staticmethod
    def _to_candidate(source_file: str, chunks: List) -> Dict:
        chunks = sorted(chunks, key=lambda item: item[1])
        profile = chunks[0][0].metadata
        best_chunks = sorted((doc for doc, _ in chunks[:MAX_CHUNKS_PER_CANDIDATE]),
                             key=lambda doc: doc.metadata["chunk_index"])
        return {
            **{key: profile[key] for key in ("name", "title", "education", "university", "employer", "seniority")},
            "source_file": source_file,
            # FAISS returns the squared L2 distance; for unit vectors, cosine = 1 - distance / 2.
            "similarity_score": round(1 - chunks[0][1] / 2, 4),
            "matched_chunks": len(chunks),
            "resume_text": "\n[...]\n".join(doc.page_content for doc in best_chunks),
        }

    # ------------------------------------------------------------------ #
    # LLM-based evaluation (the required constraint)
    # ------------------------------------------------------------------ #
    def explain_fit(self, query: str, candidates: List[Dict]) -> str:
        """Generate a text summary explaining why the top candidates fit the query."""
        if self._llm_available():
            return self._explain_with_llm(query, candidates)
        return self._explain_with_template_fallback(query, candidates)

    def _llm_available(self) -> bool:
        if self.llm_provider == "openai":
            return bool(os.environ.get("OPENAI_API_KEY"))
        return bool(os.environ.get("GOOGLE_API_KEY"))

    def _explain_with_llm(self, query: str, candidates: List[Dict]) -> str:
        resumes_block = "\n\n---\n\n".join(
            f"Candidate: {c['name']} ({c['source_file']})\n{c['resume_text']}" for c in candidates
        )
        prompt = (
            "You are a technical recruiter assistant. A recruiter searched for:\n"
            f'"{query}"\n\n'
            "Here are the top matching resumes:\n\n"
            f"{resumes_block}\n\n"
            "For each candidate, write 2-3 sentences explaining specifically why "
            "they are (or are not) a strong fit for the query, citing concrete "
            "skills/experience from their resume. Be objective and evidence-based, "
            "avoid speculation about personal characteristics not stated in the resume."
        )

        if self.llm_provider == "openai":
            from openai import OpenAI

            client = OpenAI()
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            return response.choices[0].message.content

        else:  # gemini
            import google.generativeai as genai

            genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            return response.text

    @staticmethod
    def _explain_with_template_fallback(query: str, candidates: List[Dict]) -> str:
        """No LLM key configured — produce a transparent extractive summary instead."""
        lines = [
            "[NOTE: No LLM API key detected (OPENAI_API_KEY / GOOGLE_API_KEY). "
            "Showing an extractive fallback summary instead of an LLM-generated one. "
            "Set an API key to enable full LLM-based evaluation.]\n"
        ]
        for c in candidates:
            lines.append(
                f"- {c['name']} ({c['title']}): matched query '{query}' with "
                f"cosine similarity {c['similarity_score']:.3f}. "
                f"Education: {c['education']}."
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Full pipeline
    # ------------------------------------------------------------------ #
    def search(self, query: str, top_k: int = 3, run_bias_check: bool = True) -> Dict:
        candidates = self.retrieve(query, top_k=top_k)
        explanation = self.explain_fit(query, candidates)
        result = {
            "query": query,
            "candidates": candidates,
            "llm_explanation": explanation,
        }
        if run_bias_check:
            result["bias_check"] = check_representation_skew(candidates, top_k=top_k)
        return result


if __name__ == "__main__":
    engine = TalentSearchEngine()
    output = engine.search("Find a candidate experienced in RAG and semantic search with LangChain")
    print("=== Candidates ===")
    for c in output["candidates"]:
        print(f"- {c['name']} ({c['source_file']}) similarity={c['similarity_score']:.3f}")
    print("\n=== LLM Fit Explanation ===")
    print(output["llm_explanation"])
    print("\n=== Bias Check ===")
    print(output["bias_check"])
