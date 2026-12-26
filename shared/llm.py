"""
llm.py — LLM provider configuration shared by Task 8 and Task 10.

Keys are read from environment variables or from a `.env` file in the
repository root (see `.env.example`). Nothing here falls back silently: when no
key is configured, `resolve_provider` returns None and the caller has to label
its output as a demo run.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class Provider:
    key_variable: str
    langchain_name: str
    default_model: str


PROVIDERS = {
    "openai": Provider("OPENAI_API_KEY", "openai", "gpt-6-luna"),
    "gemini": Provider("GOOGLE_API_KEY", "google_genai", "gemini-3.8-flash"),
    "groq": Provider("GROQ_API_KEY", "groq", "openai/gpt-oss-120b"),
}
PROVIDER_CHOICES = ("auto", *PROVIDERS)


def resolve_provider(requested: str = "auto") -> Optional[str]:
    """Return the provider to use, or None if its API key is not configured."""
    if requested not in PROVIDER_CHOICES:
        raise ValueError(f"Unknown LLM provider '{requested}'. Choose one of {PROVIDER_CHOICES}.")
    candidates = PROVIDERS if requested == "auto" else (requested,)
    for name in candidates:
        if os.environ.get(PROVIDERS[name].key_variable):
            return name
    return None


def model_name_for(provider: str, model_name: Optional[str] = None) -> str:
    """Explicit argument first, then the LLM_MODEL variable, then the provider's default model."""
    return model_name or os.environ.get("LLM_MODEL") or PROVIDERS[provider].default_model


def build_chat_model(provider: str, model_name: Optional[str] = None) -> BaseChatModel:
    return init_chat_model(
        model_name_for(provider, model_name),
        model_provider=PROVIDERS[provider].langchain_name,
        timeout=60,
        max_retries=2,
    )
