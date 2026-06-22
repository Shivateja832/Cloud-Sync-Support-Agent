"""
CloudSync Support Agent — Persona Detection
Triple-layer classifier: rule-based → ML → LLM fallback.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Optional, Tuple

from src.config import setup_logging

logger = setup_logging()

PERSONA_LABELS: Dict[str, str] = {
    "technical_expert": "🔧 Technical Expert",
    "frustrated_user":  "😤 Frustrated User",
    "business_exec":    "💼 Business Executive",
}

# ── Pattern lists ────────────────────────────────────────────────────────────

_TECHNICAL_PATTERNS: List[str] = [
    r"\bapi\b", r"\berror\s*code\b", r"\bstack\s*trace\b", r"\bhttp\s*[45]\d\d\b",
    r"\bwebhook\b", r"\boauth\b", r"\bjwt\b", r"\bdebugg?\b", r"\blatency\b",
    r"\bendpoint\b", r"\bpayload\b", r"\bauth(?:entication|orization)?\b",
    r"\blogs?\b", r"\bconfigur\b", r"\bssl\b", r"\bcurl\b", r"\bsdks?\b",
    r"\bparse\b", r"\bexception\b", r"\bquery\b", r"\bdns\b", r"\btls\b",
]
_FRUSTRATED_PATTERNS: List[str] = [
    r"(?:not\s+working|doesn.t\s+work|broken|terrible|awful|horrible)",
    r"(?:wasted?|hours?|days?|forever|again|still|keep)",
    r"\b(?:angry|furious|frustrated)\b",
    r"(?:terrible|worst|hate|useless|garbage|ridiculous)",
    r"(?:fix\s+this|sort\s+this|come\s+on|seriously|unacceptable)",
    r"(?:!!!|!!\?|\?\?\?)", r"\bwhy\s+(?:is|does|won.t|can.t)\b",
    r"\b(?:sick|tired|fed\s+up)\s+of\b",
]
_EXEC_PATTERNS: List[str] = [
    r"\b(?:business|revenue|roi|impact|cost)\b", r"\b(?:downtime|outage|sla)\b",
    r"\b(?:resolve|timeline|eta|when\s+will)\b", r"\b(?:team|staff|employees?)\b",
    r"\b(?:operations?|productivity|efficiency)\b",
    r"\b(?:executive|ceo|cto|vp|director)\b",
    r"\b(?:contract|vendor|procurement)\b",
    r"\b(?:summary|brief|overview|concise)\b",
    r"\b(?:affected|impact(?:ing|ed)?)\b",
]

_ALL_PATTERNS: Dict[str, List[str]] = {
    "technical_expert": _TECHNICAL_PATTERNS,
    "frustrated_user":  _FRUSTRATED_PATTERNS,
    "business_exec":    _EXEC_PATTERNS,
}


def _score_patterns(text: str, patterns: List[str]) -> int:
    tl = text.lower()
    return sum(1 for p in patterns if re.search(p, tl))


def detect_persona_rules(message: str, history: Optional[List[Dict]] = None) -> Tuple[str, float, str]:
    """
    Pure rule-based persona detection (no API key needed).
    Returns (persona_key, confidence 0-1, reasoning_str).
    """
    context = message or ""
    if history:
        recent  = " ".join(m["content"] for m in history[-4:] if m["role"] == "user")
        context = recent + " " + context

    scores = {p: _score_patterns(context, rxs) for p, rxs in _ALL_PATTERNS.items()}
    max_s  = max(scores.values())
    if max_s > 0:
        best       = max(scores, key=scores.get)
        confidence = min(0.95, 0.60 + max_s * 0.07)
    else:
        best, confidence = "frustrated_user", 0.50
    return best, confidence, f"Rule-based: {scores}"


# ── Full detector (with ML + LLM fallbacks) ─────────────────────────────────

class PersonaDetector:
    """
    Triple-layer persona classifier.
    Layer 1: regex patterns (fast, no API).
    Layer 2: scikit-learn ML model (if trained).
    Layer 3: Claude LLM (when layers 1-2 are low-confidence).
    """

    def __init__(self, client: Optional[object] = None) -> None:
        self._client = client
        self._cache: Dict[str, Tuple[str, float, str]] = {}

    def detect(
        self, message: str, history: Optional[List[Dict]] = None
    ) -> Tuple[str, float, str]:
        context = (message or "").strip()
        if history:
            recent  = " ".join(m["content"] for m in history[-4:] if m["role"] == "user")
            context = recent + " " + context

        key = hashlib.md5(context.encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]

        # Layer 1 — rules
        scores = {p: _score_patterns(context, rxs) for p, rxs in _ALL_PATTERNS.items()}
        max_s  = max(scores.values())
        if max_s >= 3:
            persona    = max(scores, key=scores.get)
            confidence = min(0.95, 0.60 + max_s * 0.07)
            result: Tuple[str, float, str] = (persona, confidence, f"Rule-based: {scores}")
            self._cache[key] = result
            return result

        # Layer 2 — ML
        try:
            from src.classifier import predict as ml_predict
            persona, confidence = ml_predict(context)
            if confidence > 0.55:
                result = (persona, confidence, f"ML: conf={confidence:.2f}")
                self._cache[key] = result
                return result
        except Exception:
            pass

        # Layer 3 — LLM
        if self._client is not None:
            try:
                resp = self._client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=120,
                    system=(
                        "Classify the user message into exactly one persona. "
                        'Respond with JSON only: {"persona":"...","confidence":0.0,"reason":"..."}\n'
                        "Personas:\n"
                        "- technical_expert: technical terms, logs, API, configs\n"
                        "- frustrated_user: emotional, frustrated, urgent complaints\n"
                        "- business_exec: ROI, SLA, timeline, business impact, concise\n"
                        "confidence is 0.0-1.0."
                    ),
                    messages=[{"role": "user", "content": f"Classify: {context[:600]}"}],
                )
                raw  = re.sub(r"^```(?:json)?\s*", "", resp.content[0].text.strip())
                raw  = re.sub(r"\s*```$", "", raw)
                data = json.loads(raw)
                persona    = data.get("persona", "frustrated_user")
                if persona not in PERSONA_LABELS:
                    persona = "frustrated_user"
                confidence = float(data.get("confidence", 0.6))
                result     = (persona, confidence, f"LLM: {data.get('reason', '')}")
                self._cache[key] = result
                return result
            except Exception as exc:
                logger.warning("LLM persona fallback failed: %s", exc)

        # Final fallback
        persona    = max(scores, key=scores.get) if max_s > 0 else "frustrated_user"
        confidence = 0.5
        result     = (persona, confidence, "Fallback")
        self._cache[key] = result
        return result
