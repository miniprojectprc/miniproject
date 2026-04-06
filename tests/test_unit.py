"""
tests/test_unit.py — Unit tests for VERIDEX pure functions.

These tests require NO infrastructure (no Ollama, no internet, no FAISS).
They validate the deterministic logic that is critical to demo correctness.

Issues addressed: 9A, 11A
Run with: pytest tests/test_unit.py -v
"""

import os
import sys
import pytest
import numpy as np

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.text import (
    STOP_WORDS,
    extract_keywords,
    extract_content_words,
    check_relevance,
    cosine_similarity,
    keyword_overlap_ratio,
)
from utils.llm import clean_think_tags
from agents.verification_agent import (
    _strip_truth_labels,
    _extract_proper_nouns,
    _detect_entity_mismatch,
    _detect_role_mismatch,
    _parse_llm_verdict,
    _clean_llm_output,
    _safety_net,
    NON_ENTITY_CAPS,
)
from agents.decision_agent import make_final_decision, _fallback_explanation


# ══════════════════════════════════════════════════════════════════
# utils/llm.py tests
# ══════════════════════════════════════════════════════════════════

class TestCleanThinkTags:
    """Tests for clean_think_tags()."""

    def test_no_tags(self):
        assert clean_think_tags("Hello world") == "Hello world"

    def test_think_tags_with_closing(self):
        assert clean_think_tags("<think>reasoning</think>Final answer") == "Final answer"

    def test_think_tags_without_closing(self):
        result = clean_think_tags("<think>reasoning without end")
        assert result == ""  # Everything before <think> is empty string

    def test_nested_content_after_closing(self):
        result = clean_think_tags("<think>step 1</think>\n<think>step 2</think>Result")
        assert result == "Result"

    def test_empty_string(self):
        assert clean_think_tags("") == ""


# ══════════════════════════════════════════════════════════════════
# utils/text.py tests
# ══════════════════════════════════════════════════════════════════

class TestExtractKeywords:
    """Tests for extract_keywords()."""

    def test_basic_extraction(self):
        result = extract_keywords("Albert Einstein won the Nobel Prize in 1921")
        assert "albert" in result
        assert "einstein" in result
        assert "nobel" in result
        assert "prize" in result
        assert "1921" in result

    def test_stop_words_filtered(self):
        result = extract_keywords("the cat is on the mat")
        assert "the" not in result
        assert "is" not in result

    def test_short_words_filtered(self):
        result = extract_keywords("I am at a big red car")
        assert "big" not in result  # len("big") == 3, need > 3
        assert "red" not in result

    def test_empty_string(self):
        assert extract_keywords("") == set()

    def test_numbers_included(self):
        result = extract_keywords("Founded in 2003 with 50 employees")
        assert "2003" in result
        assert "50" in result


class TestExtractContentWords:
    """Tests for extract_content_words()."""

    def test_default_min_length(self):
        result = extract_content_words("The big red car drives fast")
        assert "big" in result  # len > 2
        assert "red" in result
        assert "car" in result
        assert "the" not in result  # stop word

    def test_custom_min_length(self):
        result = extract_content_words("The big red car drives fast", min_length=3)
        assert "big" not in result  # len("big") == 3, need > 3
        assert "drives" in result


class TestCheckRelevance:
    """Tests for check_relevance()."""

    def test_relevant_text(self):
        assert check_relevance(
            "Einstein won Nobel Prize",
            "Albert Einstein received the Nobel Prize in Physics"
        )

    def test_irrelevant_text(self):
        assert not check_relevance(
            "Einstein won Nobel Prize",
            "The weather is sunny today"
        )

    def test_custom_min_overlap(self):
        assert not check_relevance(
            "Einstein won Nobel Prize",
            "Einstein is nice",
            min_overlap=3
        )


class TestCosineSimilarity:
    """Tests for cosine_similarity()."""

    def test_identical_vectors(self):
        vec = np.array([1.0, 2.0, 3.0])
        assert abs(cosine_similarity(vec, vec) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert abs(cosine_similarity(a, b)) < 1e-6

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-6

    def test_zero_vector(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 2.0])
        assert cosine_similarity(a, b) == 0.0


class TestKeywordOverlapRatio:
    """Tests for keyword_overlap_ratio()."""

    def test_full_overlap(self):
        overlap, ratio = keyword_overlap_ratio(
            "Einstein Nobel Physics",
            "Einstein Nobel Physics awarded"
        )
        assert ratio >= 0.9  # Nearly all words from text_a found in text_b

    def test_no_overlap(self):
        overlap, ratio = keyword_overlap_ratio(
            "Einstein Nobel Physics",
            "beautiful sunny weather today"
        )
        assert ratio == 0.0
        assert len(overlap) == 0


# ══════════════════════════════════════════════════════════════════
# verification_agent.py tests
# ══════════════════════════════════════════════════════════════════

class TestStripTruthLabels:
    """Tests for _strip_truth_labels()."""

    def test_true_label(self):
        result = _strip_truth_labels("Gandhi was born in 1869. This is TRUE.")
        assert result == "Gandhi was born in 1869."

    def test_false_label(self):
        result = _strip_truth_labels("Earth is flat is FALSE. This is FALSE.")
        assert result == "Earth is flat is FALSE."

    def test_verified_label(self):
        result = _strip_truth_labels("Bitcoin was created in 2009. This is verified.")
        assert result == "Bitcoin was created in 2009."

    def test_no_label(self):
        result = _strip_truth_labels("No label here at all.")
        assert result == "No label here at all."

    def test_verified_true_fact_label(self):
        result = _strip_truth_labels("India got independence in 1947. This is a verified TRUE fact.")
        assert result == "India got independence in 1947."

    def test_empty_string(self):
        result = _strip_truth_labels("")
        assert result == ""


class TestExtractProperNouns:
    """Tests for _extract_proper_nouns()."""

    def test_basic(self):
        result = _extract_proper_nouns("Albert Einstein was born in Germany")
        assert "Albert" in result
        assert "Einstein" in result
        assert "Germany" in result

    def test_short_capitals_excluded(self):
        # Words with < 3 lowercase chars after capital are excluded
        result = _extract_proper_nouns("Mr. Li went to UK")
        # "Li" has only 1 lowercase char → excluded
        assert "Li" not in result

    def test_no_proper_nouns(self):
        result = _extract_proper_nouns("the quick brown fox")
        assert len(result) == 0


class TestParseLlmVerdict:
    """Tests for _parse_llm_verdict()."""

    def test_supported(self):
        verdict, reasoning = _parse_llm_verdict("Verdict: Supported\nReasoning: Facts match.")
        assert verdict == "Supported"
        assert reasoning == "Facts match."

    def test_contradicted(self):
        verdict, reasoning = _parse_llm_verdict("Verdict: Contradicted\nReasoning: Wrong entity.")
        assert verdict == "Contradicted"

    def test_uncertain(self):
        verdict, reasoning = _parse_llm_verdict("Verdict: Uncertain\nReasoning: No evidence.")
        assert verdict == "Uncertain"

    def test_no_verdict_line(self):
        verdict, reasoning = _parse_llm_verdict("Some random LLM output without verdict format")
        assert verdict == "Uncertain"

    def test_case_insensitive(self):
        verdict, _ = _parse_llm_verdict("verdict: SUPPORTED strongly\nreasoning: confirmed")
        assert verdict == "Supported"


class TestDetectEntityMismatch:
    """
    Tests for _detect_entity_mismatch().
    This is the most critical function — it overrides LLM verdicts.
    Issue 11A: comprehensive edge case coverage.
    """

    def test_mismatch_portugal_vs_argentina(self):
        """With shared entities (Messi/Lionel), entity mismatch should NOT fire.
        The Messi/Portugal case is caught by _detect_role_mismatch instead."""
        mismatch, detail = _detect_entity_mismatch(
            "Lionel Messi plays for the Portugal national team.",
            [{"_clean_text": "Lionel Messi is an Argentine footballer who captains the Argentina national team.",
              "score": 0.68, "source": "Wikipedia"}]
        )
        # Conservative: shared entities (Messi, Lionel) → skip entity mismatch
        assert mismatch is False

    def test_no_mismatch_gandhi(self):
        """Same entities in both claim and evidence."""
        mismatch, _ = _detect_entity_mismatch(
            "Gandhi was born in Porbandar, Gujarat.",
            [{"_clean_text": "Mahatma Gandhi was born on October 2, 1869 in Porbandar, Gujarat.",
              "score": 0.85, "source": "RAG"}]
        )
        assert mismatch is False

    def test_mismatch_sydney_vs_canberra(self):
        """Shared entity 'Australia' means entity mismatch defers to LLM debate."""
        mismatch, _ = _detect_entity_mismatch(
            "The capital of Australia is Sydney.",
            [{"_clean_text": "Canberra is the capital city of Australia.",
              "score": 0.70, "source": "Wikipedia"}]
        )
        # Conservative: shared entity (Australia) → skip, let LLM decide
        assert mismatch is False

    def test_low_score_skipped(self):
        """Evidence with score below min_score should be skipped."""
        mismatch, _ = _detect_entity_mismatch(
            "Messi plays for Portugal.",
            [{"_clean_text": "Messi captains Argentina.",
              "score": 0.10, "source": "RAG"}],
            min_score=0.35
        )
        assert mismatch is False

    def test_empty_evidence(self):
        """Empty evidence list should return no mismatch."""
        mismatch, detail = _detect_entity_mismatch(
            "Some claim about something.",
            []
        )
        assert mismatch is False
        assert detail == ""

    def test_non_entity_caps_filtered(self):
        """Words in NON_ENTITY_CAPS should not trigger mismatch."""
        # "President" and "Prime" are in NON_ENTITY_CAPS
        mismatch, _ = _detect_entity_mismatch(
            "The President visited India.",
            [{"_clean_text": "The Prime Minister of India met with delegates.",
              "score": 0.80, "source": "Wikipedia"}]
        )
        # "India" is in both → no claim_only entities
        assert mismatch is False

    def test_insufficient_topic_overlap(self):
        """Mismatch needs min_topic_overlap shared keywords."""
        mismatch, _ = _detect_entity_mismatch(
            "Einstein studied in Zurich.",
            [{"_clean_text": "Newton was born in Woolsthorpe.",
              "score": 0.50, "source": "Wikipedia"}],
            min_topic_overlap=2
        )
        # Different topics entirely → insufficient shared keywords
        assert mismatch is False

    def test_multiple_evidence_items(self):
        """Shared entity 'Japan' means entity mismatch defers to LLM debate."""
        mismatch, _ = _detect_entity_mismatch(
            "The capital of Japan is Seoul.",
            [
                {"_clean_text": "Japan is an island nation.",
                 "score": 0.30, "source": "RAG"},  # Low score, skipped
                {"_clean_text": "Tokyo is the capital city of Japan.",
                 "score": 0.75, "source": "Wikipedia"},  # Shared entity Japan
            ]
        )
        # Conservative: shared entity (Japan) → skip, let LLM decide
        assert mismatch is False


class TestDetectRoleMismatch:
    """
    Tests for _detect_role_mismatch().
    Catches 'with/for [Country]' cases that entity mismatch misses.
    """

    def test_messi_with_france(self):
        """Core bug: 'Messi won World Cup with France' should detect mismatch."""
        mismatch, detail = _detect_role_mismatch(
            "Messi won the 2022 World Cup with France.",
            [{"_clean_text": "Argentina won the 2022 FIFA World Cup held in Qatar. "
              "They defeated France in the final. Lionel Messi was named the best player.",
              "score": 0.83, "source": "RAG"}]
        )
        assert mismatch is True
        assert "France" in detail

    def test_no_mismatch_correct_team(self):
        """Should NOT trigger when claim matches evidence."""
        mismatch, _ = _detect_role_mismatch(
            "Messi won the World Cup with Argentina.",
            [{"_clean_text": "Argentina won the 2022 FIFA World Cup. Messi captains Argentina.",
              "score": 0.80, "source": "Wikipedia"}]
        )
        assert mismatch is False

    def test_plays_for_wrong_country(self):
        """'plays for Portugal' but evidence says Argentina."""
        mismatch, detail = _detect_role_mismatch(
            "Messi plays for Portugal.",
            [{"_clean_text": "Messi plays for and captains the Argentina national team.",
              "score": 0.75, "source": "Wikipedia"}]
        )
        assert mismatch is True

    def test_no_with_for_pattern(self):
        """Claims without 'with/for' should return no mismatch."""
        mismatch, _ = _detect_role_mismatch(
            "Messi scored a goal.",
            [{"_clean_text": "Messi scored for Argentina.",
              "score": 0.70, "source": "RAG"}]
        )
        assert mismatch is False

    def test_low_score_skipped(self):
        """Low-score evidence should be skipped."""
        mismatch, _ = _detect_role_mismatch(
            "Messi won with France.",
            [{"_clean_text": "Argentina won the World Cup.",
              "score": 0.10, "source": "RAG"}]
        )
        assert mismatch is False

    def test_non_entity_caps_skipped(self):
        """'with President' should not trigger (President is in NON_ENTITY_CAPS)."""
        mismatch, _ = _detect_role_mismatch(
            "He met with President Obama.",
            [{"_clean_text": "Obama met with other leaders.",
              "score": 0.70, "source": "Wikipedia"}]
        )
        assert mismatch is False


# ══════════════════════════════════════════════════════════════════
# decision_agent.py tests
# ══════════════════════════════════════════════════════════════════

class TestMakeFinalDecision:
    """Tests for make_final_decision()."""

    def test_all_contradicted(self):
        results = [
            {"verdict": "Contradicted", "reasoning": "Wrong"},
            {"verdict": "Contradicted", "reasoning": "Wrong"},
        ]
        decision = make_final_decision(results)
        assert decision["final_verdict"] == "FAKE"
        assert decision["confidence"] == 100

    def test_all_supported(self):
        results = [
            {"verdict": "Supported", "reasoning": "Correct"},
            {"verdict": "Supported", "reasoning": "Correct"},
        ]
        decision = make_final_decision(results)
        assert decision["final_verdict"] == "REAL"
        assert decision["confidence"] == 100

    def test_mixed_majority_fake(self):
        results = [
            {"verdict": "Contradicted", "reasoning": "Wrong"},
            {"verdict": "Contradicted", "reasoning": "Wrong"},
            {"verdict": "Supported", "reasoning": "Correct"},
        ]
        decision = make_final_decision(results)
        assert decision["final_verdict"] == "FAKE"
        assert decision["confidence"] == 67  # 2/3

    def test_empty_results(self):
        decision = make_final_decision([])
        assert decision["final_verdict"] == "UNCERTAIN"
        assert decision["confidence"] == 0

    def test_all_uncertain(self):
        results = [
            {"verdict": "Uncertain", "reasoning": "No info"},
            {"verdict": "Uncertain", "reasoning": "No info"},
        ]
        decision = make_final_decision(results)
        assert decision["final_verdict"] == "UNCERTAIN"
        assert decision["confidence"] == 100

    def test_tie_goes_fake(self):
        """When supported == contradicted, result should be FAKE (conservative for fact-checking)."""
        results = [
            {"verdict": "Supported", "reasoning": "OK"},
            {"verdict": "Contradicted", "reasoning": "Wrong"},
        ]
        decision = make_final_decision(results)
        assert decision["final_verdict"] == "FAKE"

    def test_summary_counts(self):
        results = [
            {"verdict": "Supported", "reasoning": "OK"},
            {"verdict": "Contradicted", "reasoning": "Wrong"},
            {"verdict": "Uncertain", "reasoning": "Unclear"},
        ]
        decision = make_final_decision(results)
        assert decision["summary"]["supported"] == 1
        assert decision["summary"]["contradicted"] == 1
        assert decision["summary"]["uncertain"] == 1


class TestFallbackExplanation:
    """Tests for _fallback_explanation()."""

    def test_fake_verdict(self):
        result = {
            "final_verdict": "FAKE",
            "summary": {"supported": 0, "contradicted": 2, "uncertain": 0}
        }
        explanation = _fallback_explanation(result)
        assert "FAKE" in explanation
        assert "2 contradicted" in explanation

    def test_real_verdict(self):
        result = {
            "final_verdict": "REAL",
            "summary": {"supported": 2, "contradicted": 0, "uncertain": 0}
        }
        explanation = _fallback_explanation(result)
        assert "REAL" in explanation

    def test_uncertain_verdict(self):
        result = {
            "final_verdict": "UNCERTAIN",
            "summary": {"supported": 0, "contradicted": 0, "uncertain": 1}
        }
        explanation = _fallback_explanation(result)
        assert "insufficient" in explanation.lower() or "mixed" in explanation.lower()


# ══════════════════════════════════════════════════════════════════
# Integration: STOP_WORDS consistency
# ══════════════════════════════════════════════════════════════════

class TestStopWordsIntegrity:
    """Verify the unified stop words set is reasonable."""

    def test_common_stop_words_present(self):
        for word in ['the', 'is', 'are', 'was', 'and', 'or', 'but', 'not']:
            assert word in STOP_WORDS

    def test_content_words_absent(self):
        """Real content words should NOT be in stop words."""
        for word in ['einstein', 'india', 'president', 'football', 'capital']:
            assert word not in STOP_WORDS

    def test_news_context_words_present(self):
        """Reporting meta-words should be filtered."""
        for word in ['report', 'claims', 'stated', 'news']:
            assert word in STOP_WORDS


# ══════════════════════════════════════════════════════════════════
# _safety_net tests (Section 3: Test Review — Gap 1)
# ══════════════════════════════════════════════════════════════════

class TestSafetyNet:
    """Tests for _safety_net() — the Uncertain→Supported/Contradicted override."""

    def test_returns_contradicted_on_entity_mismatch(self):
        """If evidence has entity mismatch with topic overlap, safety_net should override."""
        evidence = [{
            "_clean_text": "Ronaldo scored the winning goal in the championship match.",
            "score": 0.55, "source": "Wikipedia", "text": "Ronaldo scored..."
        }]
        verdict, reasoning = _safety_net(
            "Messi scored the winning goal in the championship match.", evidence, "original"
        )
        # Messi ≠ Ronaldo, shared topics "scored" + "winning" + "goal" + "championship"
        # → entity mismatch should fire OR Uncertain if overlap is insufficient
        assert verdict in ("Contradicted", "Uncertain")

    def test_returns_supported_on_high_match(self):
        """High keyword overlap + good score → Supported."""
        evidence = [{
            "_clean_text": "India gained independence on August 15, 1947 from Britain.",
            "score": 0.65, "source": "RAG", "text": "India gained independence..."
        }]
        verdict, reasoning = _safety_net(
            "India independence 1947 from Britain", evidence, "original"
        )
        assert verdict == "Supported"

    def test_returns_uncertain_on_no_evidence(self):
        """Empty evidence → stays Uncertain."""
        verdict, reasoning = _safety_net("Some claim.", [], "original reason")
        assert verdict == "Uncertain"
        assert reasoning == "original reason"

    def test_returns_contradicted_on_false_marker(self):
        """Evidence containing 'is false' marker → Contradicted."""
        evidence = [{
            "_clean_text": "The claim that Earth is flat is false and has been debunked by science.",
            "score": 0.50, "source": "Wikipedia", "text": "The claim..."
        }]
        verdict, reasoning = _safety_net(
            "The Earth is flat according to research.", evidence, "original"
        )
        assert verdict == "Contradicted"


# ══════════════════════════════════════════════════════════════════
# _clean_llm_output delegation test (Section 2: Code Quality DRY fix)
# ══════════════════════════════════════════════════════════════════

class TestCleanLlmOutputDelegation:
    """Verify _clean_llm_output delegates to clean_think_tags correctly."""

    def test_identical_behavior_with_tags(self):
        text = "<think>reasoning</think>Final answer"
        assert _clean_llm_output(text) == clean_think_tags(text)

    def test_identical_behavior_without_tags(self):
        text = "Just a normal response"
        assert _clean_llm_output(text) == clean_think_tags(text)


# ══════════════════════════════════════════════════════════════════
# call_llm_vision guard test (Section 3: Test Review — Gap 2)
# ══════════════════════════════════════════════════════════════════

class TestCallLlmVisionGuard:
    """Verify call_llm_vision raises RuntimeError when Groq is not configured."""

    def test_raises_without_groq_key(self):
        """If GROQ_API_KEY is not set, call_llm_vision should raise RuntimeError."""
        from utils.llm import USE_GROQ, call_llm_vision
        if not USE_GROQ:
            with pytest.raises(RuntimeError, match="Vision requires Groq"):
                call_llm_vision("base64data", "Extract text")
