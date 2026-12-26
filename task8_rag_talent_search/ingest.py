"""
ingest.py — Task 8: Build the resume vector store.

Loads all resumes from `data/sample_resumes/`, splits them into chunks,
embeds them with a local sentence-transformers model (no API key required
for embedding), and persists a FAISS vector index to disk so it can be
reloaded instantly by the search engine / Streamlit app.

Every chunk carries the profile of the resume it came from (name, title,
university, employer, seniority), because a chunk from the middle of a long
resume does not contain those lines itself.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESUME_DIR = os.path.join(CURRENT_DIR, "data", "sample_resumes")
INDEX_DIR = os.path.join(CURRENT_DIR, "vector_store")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
INDEX_FORMAT = 2  # increase when the chunk metadata changes, so old indexes are rebuilt
BUILD_INFO_FILE = "build_info.json"

_SENIORITY_LEVELS = ("intern", "junior", "senior", "staff", "lead", "principal", "head", "director")
_CURRENT_JOB_RE = re.compile(r"^-\s*.+? at (.+?)\s*\(\d{4}\s*[-\u2013]\s*present\)", re.IGNORECASE | re.MULTILINE)


def _field(text: str, name: str) -> Optional[str]:
    match = re.search(rf"^{name}:[ \t]*(\S.*)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def extract_profile(text: str) -> Dict[str, str]:
    """Read the facts a resume states about itself. Anything not stated becomes "unknown"."""
    title = _field(text, "Title") or "unknown"
    education = _field(text, "Education") or "unknown"
    _, comma, university = education.partition(",")  # "M.S. in Data Science, Some University"
    current_job = _CURRENT_JOB_RE.search(text)
    title_words = re.findall(r"[a-z]+", title.lower())
    return {
        "name": _field(text, "Name") or "Unknown Candidate",
        "title": title,
        "education": education,
        "university": university.strip() if comma else education,
        "employer": current_job.group(1).strip() if current_job else "unknown",
        "seniority": next((level for level in _SENIORITY_LEVELS if level in title_words), "unknown"),
    }


def load_resumes(resume_dir: str = RESUME_DIR) -> List[Document]:
    """Load every .txt resume in the given directory as a LangChain Document."""
    docs = []
    for path in sorted(Path(resume_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"candidate_file": path.name, **extract_profile(text)}))
    return docs


def split_resumes(docs: List[Document]) -> List[Document]:
    """Split resumes into chunks numbered by their position in the resume."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for doc in docs:
        for position, chunk in enumerate(splitter.split_documents([doc])):
            chunk.metadata["chunk_index"] = position
            chunks.append(chunk)
    return chunks


def get_embeddings(embedding_model: str = EMBEDDING_MODEL) -> Embeddings:
    """Local embeddings with unit length, so a FAISS L2 distance maps directly to cosine similarity."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=embedding_model, encode_kwargs={"normalize_embeddings": True})


def _fingerprint(docs: List[Document], embedding_model: str) -> str:
    """Identifies the exact resumes and settings an index was built from."""
    content = json.dumps([INDEX_FORMAT, embedding_model, CHUNK_SIZE, CHUNK_OVERLAP,
                          [[doc.metadata["candidate_file"], doc.page_content] for doc in docs]])
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_vector_store(resume_dir: str = RESUME_DIR, index_dir: str = INDEX_DIR,
                       embedding_model: str = EMBEDDING_MODEL,
                       embeddings: Optional[Embeddings] = None) -> FAISS:
    """Chunk resumes, embed them locally, and persist a FAISS index to disk."""
    docs = load_resumes(resume_dir)
    if not docs:
        raise FileNotFoundError(f"No .txt resumes found in {resume_dir}")

    chunks = split_resumes(docs)
    vector_store = FAISS.from_documents(chunks, embeddings or get_embeddings(embedding_model))

    os.makedirs(index_dir, exist_ok=True)
    vector_store.save_local(index_dir)
    build_info = {"fingerprint": _fingerprint(docs, embedding_model), "resumes": len(docs), "chunks": len(chunks)}
    Path(index_dir, BUILD_INFO_FILE).write_text(json.dumps(build_info, indent=2), encoding="utf-8")
    print(f"[ingest] Indexed {len(docs)} resumes -> {len(chunks)} chunks. Saved to {index_dir}")
    return vector_store


def load_vector_store(resume_dir: str = RESUME_DIR, index_dir: str = INDEX_DIR,
                      embedding_model: str = EMBEDDING_MODEL,
                      embeddings: Optional[Embeddings] = None) -> FAISS:
    """Load the persisted FAISS index, or rebuild it if it is missing or the resumes have changed."""
    embeddings = embeddings or get_embeddings(embedding_model)
    build_info = Path(index_dir, BUILD_INFO_FILE)
    if build_info.exists():
        saved = json.loads(build_info.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == _fingerprint(load_resumes(resume_dir), embedding_model):
            # The index is a local file written by build_vector_store, never a download.
            return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    return build_vector_store(resume_dir, index_dir, embedding_model, embeddings)


if __name__ == "__main__":
    build_vector_store()
