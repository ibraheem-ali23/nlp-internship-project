"""Task 8: distinct candidates and a representation check limited to stated facts."""

import re
import zlib

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

import ingest
from bias_check import check_representation_skew
from rag_search import TalentSearchEngine

RESUME = """Name: {name}
Title: {title}

Experience:
{experience}

Education: M.S. in Data Science, {university}
"""


class WordHashEmbeddings(Embeddings):
    """Offline embeddings: texts that share words get similar unit vectors."""

    def embed_query(self, text):
        vector = np.zeros(256)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1
        return (vector / (np.linalg.norm(vector) or 1)).tolist()

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def build_engine(tmp_path, monkeypatch):
    for variable in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    resume_dir = tmp_path / "resumes"
    resume_dir.mkdir()
    # Ada's resume is long and mentions RAG in every line, so several of its chunks
    # outrank every other resume. This is the case that used to fill the top 3.
    long_history = "\n".join(
        f"- RAG Engineer at Company{i} (20{i:02d}-20{i + 1:02d}): Built RAG retrieval pipelines with LangChain and FAISS."
        for i in range(40)
    )
    resumes = {
        "ada.txt": ("Ada Long", "Senior RAG Engineer", long_history),
        "ben.txt": ("Ben Short", "Backend Developer", "- Developer at PayCo (2021-Present): Payment APIs, some RAG."),
        "cat.txt": ("Cat Brief", "Data Scientist", "- Analyst at DataCo (2020-Present): Dashboards and SQL reports."),
    }
    for file_name, (name, title, experience) in resumes.items():
        text = RESUME.format(name=name, title=title, experience=experience, university="Cairo University")
        (resume_dir / file_name).write_text(text, encoding="utf-8")
    store = ingest.build_vector_store(str(resume_dir), str(tmp_path / "index"), embeddings=WordHashEmbeddings())

    return lambda: TalentSearchEngine(vector_store=store)


def test_top_k_returns_distinct_resumes(build_engine):
    engine = build_engine()
    raw_hits = engine.vector_store.similarity_search("RAG retrieval with LangChain", k=3)
    assert {doc.metadata["candidate_file"] for doc in raw_hits} == {"ada.txt"}  # plain chunk search repeats Ada

    candidates = engine.retrieve("RAG retrieval with LangChain", top_k=3)
    assert [c["source_file"] for c in candidates][0] == "ada.txt"
    assert {c["source_file"] for c in candidates} == {"ada.txt", "ben.txt", "cat.txt"}
    assert all(c["name"] != "Unknown Candidate" for c in candidates)

    scores = [c["similarity_score"] for c in candidates]
    assert scores == sorted(scores, reverse=True)
    assert all(-1 <= score <= 1 for score in scores)


def test_index_is_rebuilt_when_a_resume_changes(tmp_path):
    resume_dir, index_dir = tmp_path / "resumes", tmp_path / "index"
    resume_dir.mkdir()
    (resume_dir / "a.txt").write_text("Name: A\nTitle: Engineer\n", encoding="utf-8")
    load = lambda: ingest.load_vector_store(str(resume_dir), str(index_dir), embeddings=WordHashEmbeddings())  # noqa: E731
    assert load().index.ntotal == 1
    (resume_dir / "b.txt").write_text("Name: B\nTitle: Analyst\n", encoding="utf-8")
    assert load().index.ntotal == 2


def test_profile_is_read_from_the_bundled_resumes():
    profiles = {doc.metadata["candidate_file"]: doc.metadata for doc in ingest.load_resumes()}
    assert len(profiles) == 6
    sarah = profiles["resume_01.txt"]
    assert (sarah["university"], sarah["employer"], sarah["seniority"]) == ("Stanford University", "DataForge Inc", "senior")
    assert profiles["resume_02.txt"]["seniority"] == "unknown"
    assert all(profile["employer"] != "unknown" for profile in profiles.values())


def test_skew_is_flagged_for_stated_facts_only():
    same_school = [{"name": n, "university": "Cairo University", "employer": e, "seniority": "unknown"}
                   for n, e in (("Sarah", "A"), ("Priya", "B"), ("Aisha", "C"))]
    report = check_representation_skew(same_school)
    assert set(report["distributions"]) == {"university", "employer", "seniority"}
    assert len(report["flags"]) == 1 and "university" in report["flags"][0]


def test_mixed_backgrounds_are_not_flagged():
    mixed = [{"university": u, "employer": u, "seniority": s} for u, s in (("A", "senior"), ("B", "junior"), ("C", "lead"))]
    assert check_representation_skew(mixed)["is_flagged"] is False
