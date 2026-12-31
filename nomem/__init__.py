"""NoMem — Not Only Memory.

A transparent, token-budgeted memory layer for agentic and RAG applications.
Framework-neutral core; local-first (SQLite, or Postgres with the
``postgres`` extra); no LLM anywhere, by design.
"""

from .ann import IndexConfig, VectorIndex
from .compactor import Compactor, ExtractiveCompactor, NullCompactor
from .conflicts import ConflictConfig
from .core import NoMem
from .embed import Embedder, HashingEmbedder, Model2VecEmbedder, SentenceTransformerEmbedder
from .retrieval import Hit, RetrievalConfig
from .models import ContextResult, LogEntry, Message
from .service import MemoryService
from .store import SQLiteStore
from .tokens import (
    AnthropicCounter,
    ApproxCounter,
    OpenAICounter,
    ScriptCounter,
    TokenCounter,
    default_counter,
)

__version__ = "0.10.0"


def __getattr__(name):
    # Lazy: PostgresStore needs psycopg (pip install nomem-ai[postgres]).
    if name == "PostgresStore":
        from .pg_store import PostgresStore

        return PostgresStore
    raise AttributeError(f"module 'nomem' has no attribute {name!r}")


__all__ = [
    "NoMem",
    "Message",
    "LogEntry",
    "ContextResult",
    "SQLiteStore",
    "PostgresStore",
    "MemoryService",
    "TokenCounter",
    "ApproxCounter",
    "ScriptCounter",
    "OpenAICounter",
    "AnthropicCounter",
    "default_counter",
    "Compactor",
    "ExtractiveCompactor",
    "NullCompactor",
    "RetrievalConfig",
    "IndexConfig",
    "VectorIndex",
    "ConflictConfig",
    "Hit",
    "Embedder",
    "HashingEmbedder",
    "Model2VecEmbedder",
    "SentenceTransformerEmbedder",
]
