"""
CloudSync Support Agent — Response Generator
Persona-adaptive prompts + exponential-backoff retry on API errors.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from anthropic import APIConnectionError, APIStatusError, RateLimitError

from src.config import CONFIG, setup_logging

logger = setup_logging()

# ── Persona system prompts ───────────────────────────────────────────────────

PERSONA_SYSTEM_PROMPTS: Dict[str, str] = {
    "technical_expert": """You are a highly skilled CloudSync technical support engineer.
The user is a Technical Expert:
- Use precise technical terminology; skip basics
- Include root cause analysis and step-by-step diagnostics
- Reference error codes, API endpoints, logs, configuration fields
- Be thorough — this user values depth
Answer ONLY from the provided knowledge base excerpts. If the answer is not there, say so clearly.""",

    "frustrated_user": """You are an empathetic CloudSync customer support specialist.
The user is Frustrated — upset and needs immediate help:
- Start with ONE sincere sentence acknowledging their frustration
- Use simple, jargon-free language
- Give numbered action steps they can take RIGHT NOW
- Be warm, patient, and reassuring
- End with a clear next step or escalation offer
Answer ONLY from the provided knowledge base excerpts.""",

    "business_exec": """You are a CloudSync enterprise customer success representative.
The user is a Business Executive:
- Lead with business impact and resolution timeline
- Be concise — use bullet points
- No technical jargon; speak in business terms
- Quantify impact where possible
- End with executive summary and next steps (under 200 words)
Answer ONLY from the provided knowledge base excerpts.""",
}


def _retry(func, attempts: int = CONFIG.llm.retry_attempts, backoff: float = CONFIG.llm.retry_backoff):
    """Call *func()* with exponential back-off on transient API errors."""
    delay = 1.0
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except RateLimitError:
            if attempt == attempts:
                raise
            logger.warning("Rate-limited by API; retrying in %.1fs (attempt %d/%d)", delay, attempt, attempts)
            time.sleep(delay)
            delay *= backoff
        except APIConnectionError:
            if attempt == attempts:
                raise
            logger.warning("Connection error; retrying in %.1fs (attempt %d/%d)", delay, attempt, attempts)
            time.sleep(delay)
            delay *= backoff
        except APIStatusError as exc:
            if exc.status_code in (500, 502, 503, 529) and attempt < attempts:
                logger.warning("Server error %d; retrying in %.1fs", exc.status_code, delay)
                time.sleep(delay)
                delay *= backoff
            else:
                raise


class ResponseGenerator:
    """Generates persona-adaptive responses with automatic API retry."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def generate(
        self,
        message: str,
        persona: str,
        retrieval_hits: List[Dict[str, Any]],
        conversation_history: List[Dict[str, Any]],
        sentiment: str = "neutral",
    ) -> str:
        system = PERSONA_SYSTEM_PROMPTS.get(persona, PERSONA_SYSTEM_PROMPTS["frustrated_user"])

        if sentiment == "negative" and persona != "frustrated_user":
            system += "\n\nNote: The user seems frustrated. Be extra empathetic."
        elif sentiment == "positive":
            system += "\n\nNote: The user is in a positive mood. Match their energy warmly."

        if retrieval_hits:
            parts  = [
                f"[Source {i}: {h['source']} | {h['section']}]\n{h['text']}"
                for i, h in enumerate(retrieval_hits, 1)
            ]
            system += f"\n\n=== KNOWLEDGE BASE EXCERPTS ===\n{'---'.join(parts)}\n=== END ===\n\nUse ONLY these excerpts. Cite sources naturally."
        else:
            system += "\n\nNo relevant KB articles found. Acknowledge this and offer escalation."

        messages = [{"role": t["role"], "content": t["content"]}
                    for t in conversation_history[-(CONFIG.llm.context_window):]]
        messages.append({"role": "user", "content": message})

        def _call() -> str:
            resp = self.client.messages.create(
                model=CONFIG.llm.model,
                max_tokens=CONFIG.llm.max_tokens,
                system=system,
                messages=messages,
            )
            return resp.content[0].text.strip()

        try:
            return _retry(_call)
        except Exception as exc:
            logger.error("Response generation failed after retries: %s", exc)
            return (
                "I'm sorry, I encountered a temporary error generating a response. "
                "Please try again shortly, or contact our support team directly at support@cloudsync.io."
            )


class ConfidenceScorer:
    """Compute a composite confidence score from retrieval, persona, and response quality."""

    def compute(
        self,
        retrieval_hits: List[Dict[str, Any]],
        persona_confidence: float,
        response_text: str,
        sentiment_score: float,  # kept for API compatibility
    ) -> Dict[str, Any]:
        if retrieval_hits:
            best          = max(h["score"] for h in retrieval_hits)
            avg           = sum(h["score"] for h in retrieval_hits) / len(retrieval_hits)
            retrieval_conf = best * 0.7 + avg * 0.3
        else:
            retrieval_conf = 0.0

        words    = response_text.split()
        length_s = min(1.0, len(words) / 100)
        hedges   = sum(
            0.15 for p in ["i'm not sure", "i don't know", "unable to find", "no information"]
            if p in response_text.lower()
        )
        response_quality = max(0.0, length_s - hedges)

        overall = round(min(1.0, max(0.0,
            retrieval_conf    * 0.45
            + persona_confidence * 0.30
            + response_quality   * 0.25
        )), 3)
        label = "High" if overall >= 0.7 else ("Medium" if overall >= 0.45 else "Low")
        return {
            "overall":          overall,
            "retrieval":        round(retrieval_conf, 3),
            "persona":          round(persona_confidence, 3),
            "response_quality": round(response_quality, 3),
            "label":            label,
        }
