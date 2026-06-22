"""
CloudSync Support Agent — Escalation Logic
Six-trigger escalation checker + human handoff summary generator.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.config import CONFIG, setup_logging
from src.persona import PERSONA_LABELS

logger = setup_logging()


class EscalationChecker:
    """
    Checks six independent escalation triggers:
    1. Sensitive keyword in message
    2. No relevant KB documents retrieved
    3. Best retrieval score below escalation threshold
    4. Too many low-confidence responses in a row
    5. User dissatisfaction detected multiple times
    6. Conversation turn limit reached
    """

    def __init__(
        self,
        max_turns: int       = CONFIG.escalation.max_turns_without_escalation,
        low_score_limit: int = CONFIG.escalation.low_confidence_threshold,
    ) -> None:
        self.max_turns      = max_turns
        self.low_score_limit = low_score_limit

    def should_escalate(
        self,
        message: str,
        retrieval_hits: List[Dict[str, Any]],
        turn_count: int,
        low_confidence_count: int,
        persona: str,
        dissatisfied_count: int,
    ) -> Tuple[bool, str]:
        msg_lower = (message or "").lower()

        for kw in CONFIG.escalation.keywords:
            if kw in msg_lower:
                return True, f"Sensitive topic detected: '{kw}'"

        if not retrieval_hits:
            return True, "No relevant knowledge base articles found"

        best = max(h["score"] for h in retrieval_hits)
        if best < CONFIG.retrieval.escalation_threshold:
            return True, f"Low retrieval confidence (best: {best:.2f})"

        if low_confidence_count >= self.low_score_limit:
            return True, f"Repeated low-confidence responses ({low_confidence_count}×)"

        if dissatisfied_count >= CONFIG.escalation.dissatisfaction_threshold:
            return True, f"User dissatisfied {dissatisfied_count} times"

        if turn_count >= self.max_turns:
            return True, f"Conversation limit reached ({turn_count} turns)"

        return False, ""


# ── Standalone helper used by tests ─────────────────────────────────────────

def should_escalate(
    query: str,
    retrieved_docs: List[Dict[str, Any]],
    low_conf_count: int,
    dissatisfaction_count: int,
    turn_count: int,
    max_turns: int       = CONFIG.escalation.max_turns_without_escalation,
    low_score_limit: int = CONFIG.escalation.low_confidence_threshold,
) -> Tuple[bool, str]:
    """Module-level wrapper for unit tests (no API key needed)."""
    checker = EscalationChecker(max_turns=max_turns, low_score_limit=low_score_limit)
    return checker.should_escalate(
        message=query,
        retrieval_hits=retrieved_docs,
        turn_count=turn_count,
        low_confidence_count=low_conf_count,
        persona="frustrated_user",
        dissatisfied_count=dissatisfaction_count,
    )


# ── Handoff summary builder ──────────────────────────────────────────────────

_ROUTE_MAP: Dict[str, str] = {
    "legal":       "Route to Legal immediately. Make no commitments.",
    "billing":     "Route to Billing. Review account history first.",
    "breach":      "URGENT: Engage Security team immediately.",
    "fraud":       "URGENT: Engage Security + Legal immediately.",
    "confidence":  "Tier 2 technical investigation needed.",
    "dissatisfied": "Immediate senior attention + possible service credit.",
    "limit":       "Assign dedicated support engineer.",
    "no relevant": "Outside KB scope — product team review.",
}


def build_handoff_summary(
    persona: str,
    issue_summary: str,
    conversation_history: List[Dict[str, Any]],
    retrieved_docs: List[Dict[str, Any]],
    escalation_reason: str,
    sentiment: str       = "neutral",
    sentiment_score: float = 0.0,
    llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Generate a structured handoff packet for the human agent."""
    from datetime import datetime

    # Extract numbered steps the bot already attempted
    attempted: List[str] = []
    for turn in conversation_history:
        if turn["role"] == "assistant":
            steps = re.findall(r"\d+\.\s+(.+?)(?:\n|$)", turn["content"])
            attempted.extend(steps[:3])
    attempted = list(dict.fromkeys(attempted))[:5]

    docs_used = list({h["source"] for h in retrieved_docs}) if retrieved_docs else []

    # Summarise issue via LLM if available
    issue_text = issue_summary
    if llm_client is not None:
        try:
            sr = llm_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=150,
                system="Summarise the customer's core issue in 1-2 sentences. Be specific.",
                messages=[{
                    "role": "user",
                    "content": "Conversation:\n" + "\n".join(
                        f"{t['role']}: {t['content']}"
                        for t in conversation_history[-6:]
                    ),
                }],
            )
            issue_text = sr.content[0].text.strip()
        except Exception:
            pass

    recommendation = "Escalate to Tier 2 support."
    for k, v in _ROUTE_MAP.items():
        if k.lower() in escalation_reason.lower():
            recommendation = v
            break

    priority = (
        "CRITICAL"
        if any(k in escalation_reason.lower() for k in ["breach", "fraud"])
        else (
            "HIGH"
            if any(k in escalation_reason.lower() for k in ["legal", "sensitive", "critical"])
            else "MEDIUM"
        )
    )

    return {
        "timestamp":          datetime.now().isoformat(),
        "persona":            PERSONA_LABELS.get(persona, persona),
        "issue":              issue_text,
        "escalation_reason":  escalation_reason,
        "documents_used":     docs_used,
        "attempted_steps":    attempted or ["General troubleshooting attempted"],
        "conversation_turns": len([t for t in conversation_history if t["role"] == "user"]),
        "sentiment":          sentiment,
        "sentiment_score":    round(sentiment_score, 3),
        "recommendation":     recommendation,
        "priority":           priority,
    }
