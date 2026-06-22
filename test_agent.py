"""
CloudSync AI Support Agent — Full Test Suite
Covers: persona, sentiment, escalation, retrieval, confidence, memory, rate limiter,
document loading, input validation, and robustness.
Run: pytest tests/ -v --tb=short
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.persona import detect_persona_rules as detect_persona, PERSONA_LABELS
from src.sentiment import SentimentAnalyzer
from src.escalation import EscalationChecker, should_escalate
from src.response import ConfidenceScorer
from src.memory import ConversationMemory, RateLimiter
from src.documents import load_all_documents
from src.config import CONFIG
_MAX_MSG = CONFIG.rate_limit.max_message_length


# ─────────────────────────────────────────────────────────────────────────────
#  Persona Detection
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonaDetection:

    def test_technical_expert_oauth(self):
        q = "How do I debug OAuth 2.0 authentication errors? Getting 401 and 403."
        persona, conf, _ = detect_persona(q)
        assert persona == "technical_expert"
        assert conf >= 0.60

    def test_technical_expert_api(self):
        q = "Can you provide the API endpoint configuration and webhook payload structure?"
        persona, conf, _ = detect_persona(q)
        assert persona == "technical_expert"

    def test_frustrated_user_caps(self):
        q = "I've been trying for HOURS and it's STILL not working!!! This is ridiculous!"
        persona, conf, _ = detect_persona(q)
        assert persona == "frustrated_user"
        assert conf >= 0.60

    def test_business_exec_sla(self):
        q = "What's the SLA commitment for Business plan? Team experiencing downtime."
        persona, conf, _ = detect_persona(q)
        assert persona == "business_exec"
        assert conf >= 0.60

    def test_business_exec_roi(self):
        q = "What is the ROI impact of this outage? When will operations resume?"
        persona, conf, _ = detect_persona(q)
        assert persona == "business_exec"

    def test_ambiguous_returns_valid_persona(self):
        q = "How is everything?"
        persona, conf, _ = detect_persona(q)
        assert persona in PERSONA_LABELS
        assert 0.0 <= conf <= 1.0

    def test_empty_query(self):
        persona, conf, _ = detect_persona("")
        assert persona in PERSONA_LABELS

    def test_confidence_always_in_range(self):
        for q in ["API error", "I'm angry", "business impact", "hello", "1234"]:
            _, conf, _ = detect_persona(q)
            assert 0.0 <= conf <= 1.0, f"Out-of-range confidence for: {q!r}"

    def test_returns_tuple_of_three(self):
        result = detect_persona("test message")
        assert isinstance(result, tuple) and len(result) == 3

    def test_persona_labels_exist(self):
        for k in ["technical_expert", "frustrated_user", "business_exec"]:
            assert k in PERSONA_LABELS
            assert len(PERSONA_LABELS[k]) > 0

    def test_long_input(self):
        persona, conf, _ = detect_persona("api error " * 500)
        assert persona in PERSONA_LABELS

    def test_special_characters(self):
        persona, conf, _ = detect_persona("<script>alert('xss')</script>")
        assert persona in PERSONA_LABELS

    def test_unicode(self):
        persona, conf, _ = detect_persona("API 错误 401 오류")
        assert persona in PERSONA_LABELS


# ─────────────────────────────────────────────────────────────────────────────
#  Sentiment Analysis
# ─────────────────────────────────────────────────────────────────────────────

class TestSentimentAnalysis:

    def setup_method(self):
        self.analyzer = SentimentAnalyzer()

    def test_positive(self):
        s, score = self.analyzer.analyze("This is great, thank you so much!")
        assert s == "positive"
        assert score > 0

    def test_negative(self):
        s, score = self.analyzer.analyze("This is terrible and broken, I hate it!")
        assert s == "negative"
        assert score < 0

    def test_neutral(self):
        s, score = self.analyzer.analyze("I need to reset my password.")
        assert s == "neutral"

    def test_caps_boost(self):
        s, _ = self.analyzer.analyze("THIS IS AWFUL AND TERRIBLE!!!")
        assert s == "negative"

    def test_score_range(self):
        for text in ["great", "awful", "neutral phrase", "!!!???###", ""]:
            _, score = self.analyzer.analyze(text)
            assert -1.0 <= score <= 1.0, f"Score out of range for: {text!r}"

    def test_get_label(self):
        assert "😊" in self.analyzer.get_label("positive")
        assert "😤" in self.analyzer.get_label("negative")
        assert "😐" in self.analyzer.get_label("neutral")

    def test_special_chars(self):
        for text in ["!!!???###", "<script>", "\n\t\r", "👍👎"]:
            s, score = self.analyzer.analyze(text)
            assert s in ("positive", "negative", "neutral")

    def test_empty_string(self):
        s, score = self.analyzer.analyze("")
        assert s == "neutral"
        assert score == 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  Escalation Logic
# ─────────────────────────────────────────────────────────────────────────────

class TestEscalationLogic:

    def test_sensitive_keyword_fraud(self):
        ok, reason = should_escalate("Someone fraudulently charged my account!", [], 0, 0, 1)
        assert ok is True
        assert "Sensitive" in reason

    def test_sensitive_keyword_lawsuit(self):
        ok, reason = should_escalate("I'm going to take legal action via lawsuit", [], 0, 0, 1)
        assert ok is True

    def test_no_docs_triggers(self):
        ok, reason = should_escalate("how to login?", [], 0, 0, 1)
        assert ok is True
        assert "No relevant" in reason

    def test_good_docs_no_escalation(self):
        docs = [{"score": 0.85, "text": "...", "source": "faq.md", "section": "Login", "page": 1}]
        ok, _ = should_escalate("how to login?", docs, 0, 0, 1)
        assert ok is False

    def test_low_retrieval_score(self):
        docs = [{"score": 0.10, "text": "...", "source": "faq.md", "section": "X", "page": 1}]
        ok, reason = should_escalate("query", docs, 0, 0, 1)
        assert ok is True

    def test_repeated_low_confidence(self):
        docs = [{"score": 0.85, "text": "...", "source": "faq.md", "section": "X", "page": 1}]
        ok, reason = should_escalate("query", docs, 3, 0, 1)
        assert ok is True

    def test_dissatisfaction_count(self):
        docs = [{"score": 0.85, "text": "...", "source": "faq.md", "section": "X", "page": 1}]
        ok, reason = should_escalate("still not working", docs, 0, 2, 1)
        assert ok is True

    def test_turn_limit(self):
        docs = [{"score": 0.85, "text": "...", "source": "faq.md", "section": "X", "page": 1}]
        ok, reason = should_escalate("query", docs, 0, 0, 6)
        assert ok is True

    def test_multiple_signals(self):
        docs = [{"score": 0.30, "text": "...", "source": "faq.md", "section": "X", "page": 1}]
        ok, _ = should_escalate("still broken", docs, 3, 2, 5)
        assert ok is True

    def test_return_types(self):
        result, reason = should_escalate("test", [], 0, 0, 1)
        assert isinstance(result, bool)
        assert isinstance(reason, str)


# ─────────────────────────────────────────────────────────────────────────────
#  Confidence Scoring
# ─────────────────────────────────────────────────────────────────────────────

class TestConfidenceScoring:

    def setup_method(self):
        self.scorer = ConfidenceScorer()

    def test_output_keys(self):
        result = self.scorer.compute([], 0.5, "A good answer here.", 0.0)
        for key in ("overall", "retrieval", "persona", "response_quality", "label"):
            assert key in result

    def test_empty_hits(self):
        result = self.scorer.compute([], 0.0, "", 0.0)
        assert 0.0 <= result["overall"] <= 1.0
        assert result["label"] == "Low"

    def test_high_confidence(self):
        docs = [{"score": 0.95}]
        result = self.scorer.compute(docs, 0.95, " ".join(["word"] * 150), 0.5)
        assert result["overall"] >= 0.5
        assert result["label"] in ("High", "Medium")

    def test_label_mapping(self):
        for persona_conf, text, expected_label_prefix in [
            (0.0, "", "Low"),
            (0.95, " ".join(["word"] * 150), "High"),
        ]:
            docs = [{"score": persona_conf}] if persona_conf > 0 else []
            result = self.scorer.compute(docs, persona_conf, text, 0.0)
            assert result["label"] in ("Low", "Medium", "High")

    def test_overall_in_range(self):
        for hits, persona_conf in [([], 0.0), ([{"score": 0.5}], 0.7), ([{"score": 1.0}], 1.0)]:
            r = self.scorer.compute(hits, persona_conf, "some text here with words", 0.0)
            assert 0.0 <= r["overall"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
#  Conversation Memory
# ─────────────────────────────────────────────────────────────────────────────

class TestConversationMemory:

    def test_add_and_retrieve_turn(self):
        mem = ConversationMemory()
        mem.add_turn("user", "Hello")
        mem.add_turn("assistant", "Hi there!")
        assert len(mem.history) == 2
        assert mem.history[0]["role"] == "user"

    def test_extract_key_facts_error_code(self):
        mem = ConversationMemory()
        mem.extract_key_facts("I keep getting error 404 when calling the API")
        assert any("404" in f for f in mem.key_facts)

    def test_extract_key_facts_feature(self):
        mem = ConversationMemory()
        mem.extract_key_facts("My backup is failing")
        assert any("backup" in f for f in mem.key_facts)

    def test_key_facts_capped_at_10(self):
        mem = ConversationMemory()
        for i in range(20):
            mem.extract_key_facts(f"Error {400 + i} in sync feature {i}")
        assert len(mem.key_facts) <= 10

    def test_reset_clears_state(self):
        mem = ConversationMemory()
        mem.add_turn("user", "test")
        mem.extract_key_facts("API error 401")
        old_sid = mem.session_id
        mem.reset()
        assert len(mem.history) == 0
        assert len(mem.key_facts) == 0
        assert mem.session_id != old_sid

    def test_context_summary_empty(self):
        mem = ConversationMemory()
        assert mem.get_context_summary() == ""

    def test_context_summary_nonempty(self):
        mem = ConversationMemory()
        mem.extract_key_facts("Error 403 on API")
        s = mem.get_context_summary()
        assert "403" in s or "api" in s.lower()


# ─────────────────────────────────────────────────────────────────────────────
#  Rate Limiter
# ─────────────────────────────────────────────────────────────────────────────

class TestRateLimiter:

    def test_allows_within_limit(self):
        rl = RateLimiter(requests_per_minute=5)
        for _ in range(5):
            rl.check()  # should not raise

    def test_raises_when_exceeded(self):
        rl = RateLimiter(requests_per_minute=3)
        for _ in range(3):
            rl.check()
        with pytest.raises(RuntimeError, match="Rate limit exceeded"):
            rl.check()

    def test_reset_clears_count(self):
        rl = RateLimiter(requests_per_minute=2)
        rl.check()
        rl.check()
        rl.reset()
        rl.check()  # should not raise after reset


# ─────────────────────────────────────────────────────────────────────────────
#  Document Loading
# ─────────────────────────────────────────────────────────────────────────────

class TestDocumentLoading:

    def test_loads_without_crash(self):
        chunks = load_all_documents()
        assert isinstance(chunks, list)

    def test_chunks_have_required_keys(self):
        chunks = load_all_documents()
        for chunk in chunks[:10]:
            for key in ("text", "source", "section", "page"):
                assert key in chunk, f"Missing key {key!r} in chunk"

    def test_min_chunk_size(self):
        chunks = load_all_documents()
        for chunk in chunks:
            assert len(chunk["text"]) >= 50, "Chunk below min size"

    def test_returns_list_type(self):
        result = load_all_documents()
        assert isinstance(result, list)


# ─────────────────────────────────────────────────────────────────────────────
#  Integration (requires ANTHROPIC_API_KEY)
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegration:

    @pytest.fixture
    def agent(self):
        from src.agent import SupportAgent
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            pytest.skip("No ANTHROPIC_API_KEY in environment")
        return SupportAgent(api_key=key)

    def test_empty_message_raises(self, agent):
        with pytest.raises(ValueError):
            agent.chat("")

    def test_whitespace_message_raises(self, agent):
        with pytest.raises(ValueError):
            agent.chat("   \n\t  ")

    def test_oversized_message_truncated(self, agent):
        huge = "password reset " * 1000
        result = agent.chat(huge)
        assert "response" in result

    def test_chat_returns_expected_keys(self, agent):
        result = agent.chat("How do I reset my password?")
        for key in ("response", "persona", "confidence_scores", "sentiment", "escalated"):
            assert key in result

    def test_analytics_returns_dict(self, agent):
        analytics = agent.get_analytics()
        assert isinstance(analytics, dict)

    def test_reset_session(self, agent):
        agent.chat("Hello")
        assert agent.turn_count == 1
        agent.reset_session()
        assert agent.turn_count == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
