"""
CloudSync Support Agent — Sentiment Analysis
Rule-based with score from -1.0 to +1.0.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

_POSITIVE: List[str] = [
    "thanks", "thank you", "great", "excellent", "perfect", "awesome", "love",
    "helpful", "resolved", "fixed", "works", "working", "appreciate", "wonderful",
    "fantastic", "brilliant", "good", "nice", "happy", "pleased", "satisfied",
]
_NEGATIVE: List[str] = [
    "terrible", "awful", "horrible", "bad", "broken", "useless", "garbage",
    "hate", "angry", "furious", "frustrated", "ridiculous", "unacceptable",
    "worst", "fail", "failed", "failing", "wrong", "stupid", "disgusting",
    "never works", "still broken", "not working", "wasted", "waste",
]

_LABEL_MAP: Dict[str, str] = {
    "positive": "😊 Positive",
    "negative": "😤 Negative",
    "neutral":  "😐 Neutral",
}


class SentimentAnalyzer:
    """Lightweight sentiment analysis — no external model required."""

    def analyze(self, text: str) -> Tuple[str, float]:
        """
        Returns (sentiment, score).
        sentiment ∈ {positive, negative, neutral}.
        score ∈ [-1.0, +1.0].
        """
        tl   = (text or "").lower()
        pos  = sum(1 for w in _POSITIVE if w in tl)
        neg  = sum(1 for w in _NEGATIVE if w in tl)

        excl_count  = text.count("!")
        words       = text.split()
        caps_ratio  = sum(1 for w in words if len(w) > 1 and w.isupper()) / max(len(words), 1)
        neg_boost   = min(excl_count * 0.3 + caps_ratio * 2, 2.0)
        neg        += neg_boost

        total = pos + neg
        if total == 0:
            return "neutral", 0.0

        score = max(-1.0, min(1.0, (pos - neg) / total))
        if score > 0.15:
            sentiment = "positive"
        elif score < -0.15:
            sentiment = "negative"
        else:
            sentiment = "neutral"
        return sentiment, round(score, 3)

    @staticmethod
    def get_label(sentiment: str) -> str:
        return _LABEL_MAP.get(sentiment, "😐 Neutral")
