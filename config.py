"""
CloudSync Support Agent — Centralised Configuration
All tunable parameters in one place; loaded once at import time.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).parent.parent
DATA_DIR       = ROOT_DIR / "data"
CHROMA_DIR     = ROOT_DIR / ".chroma_db"
DB_PATH        = ROOT_DIR / "analytics.db"
LOG_FILE       = ROOT_DIR / "support_agent.log"
CONFIG_FILE    = ROOT_DIR / "config.json"

# ── Logging ────────────────────────────────────────────────────────────────
def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger with file + console handlers (idempotent)."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    logger  = logging.getLogger("cloudsync")
    if logger.handlers:
        return logger
    logger.setLevel(numeric)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    fh  = logging.FileHandler(str(LOG_FILE), encoding="utf-8")
    fh.setFormatter(fmt)
    ch  = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ── Dataclasses ────────────────────────────────────────────────────────────
@dataclass
class EmbeddingConfig:
    model: str      = "all-MiniLM-L6-v2"
    dimension: int  = 384
    cache: bool     = True


@dataclass
class RetrievalConfig:
    top_k: int                  = 5
    similarity_threshold: float = 0.35
    escalation_threshold: float = 0.28
    min_chunk_size: int         = 50
    bm25_weight: float          = 0.35   # NEW: weight for BM25 in hybrid retrieval
    vector_weight: float        = 0.65   # NEW: weight for vector in hybrid retrieval


@dataclass
class EscalationConfig:
    keywords: List[str] = field(default_factory=lambda: [
        "lawsuit", "legal action", "attorney", "lawyer", "sue", "court",
        "fraud", "chargeback", "dispute", "regulatory", "gdpr request",
        "data breach", "account hacked", "stolen", "refund", "cancel account",
    ])
    low_confidence_threshold: int    = 3
    max_turns_without_escalation: int = 6
    dissatisfaction_threshold: int   = 2


@dataclass
class LLMConfig:
    model: str      = "claude-sonnet-4-6"
    max_tokens: int = 700
    context_window: int = 8
    retry_attempts: int  = 3          # NEW: retry on transient API errors
    retry_backoff:  float = 1.5       # NEW: exponential back-off multiplier


@dataclass
class RateLimitConfig:                # NEW: per-session rate limiting
    requests_per_minute: int = 30
    max_message_length: int  = 4000


@dataclass
class AppConfig:
    embedding:   EmbeddingConfig   = field(default_factory=EmbeddingConfig)
    retrieval:   RetrievalConfig   = field(default_factory=RetrievalConfig)
    escalation:  EscalationConfig  = field(default_factory=EscalationConfig)
    llm:         LLMConfig         = field(default_factory=LLMConfig)
    rate_limit:  RateLimitConfig   = field(default_factory=RateLimitConfig)


def load_config() -> AppConfig:
    """Load config.json if present; fall back to defaults gracefully."""
    cfg = AppConfig()
    if CONFIG_FILE.exists():
        try:
            raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            r   = raw.get("retrieval", {})
            cfg.retrieval.top_k               = r.get("top_k", cfg.retrieval.top_k)
            cfg.retrieval.similarity_threshold = r.get("similarity_threshold", cfg.retrieval.similarity_threshold)
            cfg.retrieval.escalation_threshold = r.get("escalation_threshold", cfg.retrieval.escalation_threshold)
            e = raw.get("escalation", {})
            if "keywords" in e:
                cfg.escalation.keywords = e["keywords"]
            cfg.escalation.low_confidence_threshold     = e.get("low_confidence_threshold", cfg.escalation.low_confidence_threshold)
            cfg.escalation.max_turns_without_escalation = e.get("max_turns_without_escalation", cfg.escalation.max_turns_without_escalation)
            l = raw.get("llm", {})
            cfg.llm.model       = l.get("model", cfg.llm.model)
            cfg.llm.max_tokens  = l.get("max_tokens", cfg.llm.max_tokens)
        except Exception:
            pass  # silently fall back to defaults
    return cfg


# Singleton — import and use `CONFIG` everywhere
CONFIG = load_config()
