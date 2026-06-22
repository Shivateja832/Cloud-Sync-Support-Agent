"""
CloudSync AI Support Agent — Core Orchestrator
Wires together all modules: RAG · Persona · Sentiment · Memory ·
Confidence · Escalation · Feedback · Analytics · Rate-limiting
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from anthropic import Anthropic

from src.config import CONFIG, setup_logging
from src.database import AnalyticsDB
from src.documents import load_all_documents
from src.escalation import EscalationChecker, build_handoff_summary, should_escalate
from src.memory import ConversationMemory, RateLimiter
from src.persona import PERSONA_LABELS, PersonaDetector, detect_persona_rules
from src.response import ConfidenceScorer, ResponseGenerator
from src.retrieval import BM25Index, HybridRetriever, VectorStore
from src.sentiment import SentimentAnalyzer

logger = setup_logging()

# Re-export for backward-compat with existing tests
MAX_MESSAGE_LENGTH = CONFIG.rate_limit.max_message_length
detect_persona     = detect_persona_rules


class SupportAgent:
    """
    CloudSync AI Support Agent — production-ready.

    All heavy resources (vector store, BM25 index, Anthropic client) are
    constructed once and reused across turns.  Session state is cleanly
    reset via :meth:`reset_session`.
    """

    def __init__(self, api_key: str, rebuild_index: bool = False) -> None:
        logger.info("Initialising SupportAgent…")
        self.client = Anthropic(api_key=api_key)

        # ── Retrieval ────────────────────────────────────────────────────
        self._vector_store = VectorStore()
        self._bm25_index   = BM25Index()
        chunks = load_all_documents()
        self._vector_store.build_index(chunks, force_rebuild=rebuild_index)
        self._bm25_index.build(chunks)
        self._retriever = HybridRetriever(self._vector_store, self._bm25_index)

        # ── Sub-systems ───────────────────────────────────────────────────
        self._persona_detector   = PersonaDetector(self.client)
        self._escalation_checker = EscalationChecker()
        self._response_generator = ResponseGenerator(self.client)
        self._sentiment_analyzer = SentimentAnalyzer()
        self._confidence_scorer  = ConfidenceScorer()
        self._analytics          = AnalyticsDB()
        self._rate_limiter       = RateLimiter()

        # ── Per-session state (also reset in reset_session) ───────────────
        self._memory               = ConversationMemory()
        self.turn_count:            int   = 0
        self.low_confidence_count:  int   = 0
        self.dissatisfied_count:    int   = 0
        self._all_retrieved_docs:   List  = []
        self.is_escalated:          bool  = False
        self.current_persona:       str   = "frustrated_user"
        self.persona_confidence:    float = 0.0
        self.last_confidence_scores: Dict = {}

        logger.info("SupportAgent ready")

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def conversation_history(self) -> List[Dict[str, Any]]:
        """Expose raw history list (used by Streamlit UI)."""
        return self._memory.history

    def chat(self, user_message: str) -> Dict[str, Any]:
        """
        Process one user turn and return a rich result dict.

        Raises
        ------
        ValueError
            If *user_message* is empty or whitespace-only.
        RuntimeError
            If the session rate limit is exceeded.
        """
        # ── Validate & rate-limit ────────────────────────────────────────
        if not (user_message or "").strip():
            raise ValueError("Message cannot be empty.")
        self._rate_limiter.check()

        user_message = user_message.strip()
        if len(user_message) > MAX_MESSAGE_LENGTH:
            logger.warning("Message truncated: %d > %d chars", len(user_message), MAX_MESSAGE_LENGTH)
            user_message = user_message[:MAX_MESSAGE_LENGTH]

        self.turn_count += 1
        turn_id = hashlib.md5(
            f"{self._memory.session_id}:{self.turn_count}".encode()
        ).hexdigest()[:12]
        logger.info("[Turn %d] %.80s", self.turn_count, user_message)

        # ── Analyse ──────────────────────────────────────────────────────
        sentiment, sentiment_score = self._sentiment_analyzer.analyze(user_message)
        persona, confidence, persona_reason = self._persona_detector.detect(
            user_message, self._memory.history
        )
        self.current_persona    = persona
        self.persona_confidence = confidence
        self._memory.extract_key_facts(user_message)

        if self._detect_dissatisfaction(user_message):
            self.dissatisfied_count += 1

        # ── Retrieve (hybrid BM25 + vector) ──────────────────────────────
        hits = self._retriever.retrieve(user_message, top_k=CONFIG.retrieval.top_k)
        self._all_retrieved_docs.extend(hits)
        if not hits or max(h["score"] for h in hits) < CONFIG.retrieval.similarity_threshold:
            self.low_confidence_count += 1

        # ── Escalation check ─────────────────────────────────────────────
        should_esc, esc_reason = self._escalation_checker.should_escalate(
            message=user_message,
            retrieval_hits=hits,
            turn_count=self.turn_count,
            low_confidence_count=self.low_confidence_count,
            persona=persona,
            dissatisfied_count=self.dissatisfied_count,
        )

        handoff_summary: Optional[Dict[str, Any]] = None
        if should_esc and not self.is_escalated:
            self.is_escalated = True
            handoff_summary   = build_handoff_summary(
                persona=persona,
                issue_summary=user_message,
                conversation_history=self._memory.history,
                retrieved_docs=self._all_retrieved_docs,
                escalation_reason=esc_reason,
                sentiment=sentiment,
                sentiment_score=sentiment_score,
                llm_client=self.client,
            )

        # ── Generate response ────────────────────────────────────────────
        response_text = self._response_generator.generate(
            message=user_message,
            persona=persona,
            retrieval_hits=hits,
            conversation_history=self._memory.history,
            sentiment=sentiment,
        )

        # ── Confidence ───────────────────────────────────────────────────
        conf_scores = self._confidence_scorer.compute(
            retrieval_hits=hits,
            persona_confidence=confidence,
            response_text=response_text,
            sentiment_score=sentiment_score,
        )
        self.last_confidence_scores = conf_scores

        # ── Persist ──────────────────────────────────────────────────────
        self._memory.add_turn("user", user_message, meta={"sentiment": sentiment})
        self._memory.add_turn("assistant", response_text, meta={"persona": persona, "confidence": conf_scores})

        self._analytics.log_conversation({
            "id":                 turn_id,
            "session_id":         self._memory.session_id,
            "user_message":       user_message,
            "agent_response":     response_text,
            "persona":            persona,
            "persona_confidence": confidence,
            "sentiment":          sentiment,
            "sentiment_score":    sentiment_score,
            "retrieval_score":    max((h["score"] for h in hits), default=0),
            "escalated":          self.is_escalated,
            "turn_count":         self.turn_count,
        })

        return {
            "id":                  turn_id,
            "response":            response_text,
            "persona":             persona,
            "persona_label":       PERSONA_LABELS.get(persona, persona),
            "persona_confidence":  round(confidence * 100, 1),
            "sentiment":           sentiment,
            "sentiment_score":     sentiment_score,
            "sentiment_label":     self._sentiment_analyzer.get_label(sentiment),
            "retrieved_docs":      hits,
            "escalated":           self.is_escalated,
            "escalation_reason":   esc_reason if self.is_escalated else "",
            "handoff_summary":     handoff_summary,
            "confidence_scores":   conf_scores,
            "turn_count":          self.turn_count,
            "session_id":          self._memory.session_id,
            "key_facts":           self._memory.key_facts.copy(),
            "metadata": {
                "low_confidence_count": self.low_confidence_count,
                "dissatisfied_count":   self.dissatisfied_count,
                "persona_reason":       persona_reason,
                "best_retrieval_score": max((h["score"] for h in hits), default=0),
            },
        }

    def submit_feedback(
        self, turn_id: str, rating: int, helpful: bool, comment: str = ""
    ) -> bool:
        try:
            self._analytics.log_feedback(
                session_id=self._memory.session_id,
                conv_id=turn_id,
                rating=rating,
                helpful=helpful,
                comment=comment,
            )
            return True
        except Exception as exc:
            logger.error("Feedback error: %s", exc)
            return False

    def get_analytics(self) -> Dict[str, Any]:
        return self._analytics.get_analytics_summary()

    def reset_session(self) -> None:
        self._analytics.log_session(self._memory.session_id, {
            "started_at":   self._memory.started_at,
            "ended_at":     datetime.now().isoformat(),
            "total_turns":  self.turn_count,
            "escalated":    self.is_escalated,
            "final_persona": self.current_persona,
            "resolved":     not self.is_escalated,
        })
        self._memory.reset()
        self._rate_limiter.reset()
        self.turn_count             = 0
        self.low_confidence_count   = 0
        self.dissatisfied_count     = 0
        self._all_retrieved_docs    = []
        self.is_escalated           = False
        self.current_persona        = "frustrated_user"
        self.persona_confidence     = 0.0
        self.last_confidence_scores = {}

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    def _detect_dissatisfaction(message: str) -> bool:
        patterns = [
            r"(?:still not|doesn['\"]t help|not helpful|that didn['\"]t|useless|wrong answer)",
            r"(?:i already|i said|not what i asked|please read|not working still)",
            r"(?:terrible|awful|horrible|unacceptable|ridiculous)",
        ]
        ml = message.lower()
        return any(re.search(p, ml) for p in patterns)
