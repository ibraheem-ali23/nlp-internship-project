"""
rag_search.py — Task 8: RAG-Powered Talent Search Engine (Industry Level)

Pipeline:
    1. Embed the recruiter's natural-language query.
    2. Retrieve the top-3 most similar resume chunks from the FAISS vector DB.
    3. Pass those resumes to an LLM (OpenAI by default; Gemini optional) to
       generate a text summary explaining *why* each candidate fits the query
       (the required "LLM-Based Evaluation" constraint).
    4. BONUS: run a bias/representation check across the retrieved set.

If no LLM API key is configured, `explain_fit()` gracefully falls back to a
transparent, template-based extractive summary so the rest of the pipeline
(retrieval, ranking, bias check) still runs end-to-end for demo purposes.
"""

import os
import re
from typing import Dict, List, Optional

from bias_check import check_representation_skew
from ingest import load_vector_store


def _extract_name(text: str) -> str:
    match = re.search(r"Name:\s*(.+)", text)
    return match.group(1).strip() if match else "Unknown Candidate"


def _extract_field(text: str, field: str) -> str:
    match = re.search(rf"{field}:\s*(.+)", text)
    return match.group(1).strip() if match else "unknown"


class TalentSearchEngine:
    """Semantic resume search with LLM-generated fit explanations."""

    def __init__(self, llm_provider: str = "openai", model_name: Optional[str] = None):
        """
        Args:
            llm_provider: "openai" or "gemini". Falls back to a template-based
                          explanation automatically if no API key is set.
            model_name: override the default chat model for the chosen provider.
        """
        self.llm_provider = llm_provider
        self.model_name = model_name or ("gpt-4o-mini" if llm_provider == "openai" else "gemini-1.5-flash")
        self.vector_store = load_vector_store()

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        results = self.vector_store.similarity_search_with_score(query, k=top_k)
        candidates = []
        for doc, score in results:
            content = doc.page_content
            candidates.append({
                "name": _extract_name(content),
                "title": _extract_field(content, "Title"),
                "university": _extract_field(content, "Education"),
                "resume_text": content,
                "similarity_score": float(score),
                "source_file": doc.metadata.get("candidate_file", "unknown"),
            })
        return candidates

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
                f"vector similarity score {c['similarity_score']:.3f}. "
                f"Education: {c['university']}."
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
        print(f"- {c['name']} ({c['source_file']}) score={c['similarity_score']:.3f}")
    print("\n=== LLM Fit Explanation ===")
    print(output["llm_explanation"])
    print("\n=== Bias Check ===")
    print(output["bias_check"])
