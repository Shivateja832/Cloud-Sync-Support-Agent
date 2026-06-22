"""
CloudSync Support Agent — Conversation Memory & Rate Limiter
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.config import CONFIG, setup_logging

logger = setup_logging()


class ConversationMemory:
    """Stores multi-turn history with key-fact extraction."""

    def __init__(self) -> None:
        self.history:           List[Dict[str, Any]] = []
        self.key_facts:         List[str]            = []
        self.unresolved_issues: List[str]            = []
        self.session_id: str   = hashlib.md5(str(time.time()).encode()).hexdigest()[:12]
        self.started_at: str   = datetime.now().isoformat()

    def add_turn(self, role: str, content: str, meta: Optional[Dict[str, Any]] = None) -> None:
        self.history.append({
            "role":      role,
            "content":   content,
            "timestamp": datetime.now().isoformat(),
            "meta":      meta or {},
        })

    def extract_key_facts(self, user_message: str) -> None:
        for code in re.findall(r"\b(?:error|code|http)\s*:?\s*(\d{3,})\b", user_message, re.I):
            fact = f"Error code: {code}"
            if fact not in self.key_facts:
                self.key_facts.append(fact)
        for feat in set(re.findall(
            r"\b(?:sync|backup|restore|webhook|api|dashboard|billing|password|login)\b",
            user_message, re.I
        )):
            fact = f"Feature: {feat.lower()}"
            if fact not in self.key_facts:
                self.key_facts.append(fact)
        self.key_facts = self.key_facts[-10:]

    def get_context_summary(self) -> str:
        if not self.key_facts:
            return ""
        return "Key facts from this conversation: " + "; ".join(self.key_facts)

    def reset(self) -> None:
        self.history           = []
        self.key_facts         = []
        self.unresolved_issues = []
        self.session_id        = hashlib.md5(str(time.time()).encode()).hexdigest()[:12]
        self.started_at        = datetime.now().isoformat()


class RateLimiter:
    """
    Sliding-window rate limiter.
    Raises RuntimeError when requests_per_minute is exceeded.
    """

    def __init__(
        self,
        requests_per_minute: int = CONFIG.rate_limit.requests_per_minute,
    ) -> None:
        self._limit = requests_per_minute
        self._timestamps: deque = deque()

    def check(self) -> None:
        """Call before processing each request. Raises if rate exceeded."""
        now = time.monotonic()
        # Drop timestamps older than 60 s
        while self._timestamps and now - self._timestamps[0] > 60.0:
            self._timestamps.popleft()
        if len(self._timestamps) >= self._limit:
            raise RuntimeError(
                f"Rate limit exceeded: max {self._limit} requests/minute. "
                "Please wait a moment before sending another message."
            )
        self._timestamps.append(now)

    def reset(self) -> None:
        self._timestamps.clear()
