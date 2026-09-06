"""
ingest.py — Task 8: Build the resume vector store.

Loads all resumes from `data/sample_resumes/`, splits them into chunks,
embeds them with a local sentence-transformers model (no API key required
for embedding), and persists a FAISS vector index to disk so it can be
reloaded instantly by the search engine / Streamlit app.
"""

import os
from typing import List

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESUME_DIR = os.path.join(CURRENT_DIR, "data", "sample_resumes")
INDEX_DIR = os.path.join(CURRENT_DIR, "vector_store")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_resumes(resume_dir: str = RESUME_DIR) -> List:
    """Load every .txt resume in the given directory as a LangChain Document."""
    loader = DirectoryLoader(resume_dir, glob="*.txt", loader_cls=TextLoader)
    docs = loader.load()
    for doc in docs:
        doc.metadata["candidate_file"] = os.path.basename(doc.metadata.get("source", "unknown"))
    return docs


def build_vector_store(resume_dir: str = RESUME_DIR, index_dir: str = INDEX_DIR,
                        embedding_model: str = EMBEDDING_MODEL) -> FAISS:
    """Chunk resumes, embed them locally, and persist a FAISS index to disk."""
    docs = load_resumes(resume_dir)
    if not docs:
        raise FileNotFoundError(f"No .txt resumes found in {resume_dir}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vector_store = FAISS.from_documents(chunks, embeddings)

    os.makedirs(index_dir, exist_ok=True)
    vector_store.save_local(index_dir)
    print(f"[ingest] Indexed {len(docs)} resumes -> {len(chunks)} chunks. Saved to {index_dir}")
    return vector_store


def load_vector_store(index_dir: str = INDEX_DIR, embedding_model: str = EMBEDDING_MODEL) -> FAISS:
    """Load a previously persisted FAISS index. Builds it fresh if it doesn't exist yet."""
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    if not os.path.exists(index_dir):
        return build_vector_store(embedding_model=embedding_model)
    return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)


if __name__ == "__main__":
    build_vector_store()
