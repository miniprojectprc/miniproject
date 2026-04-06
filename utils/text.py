"""
utils/text.py — Shared text processing utilities.

Unified stop words, keyword extraction, relevance checking,
and cosine similarity functions used across all agents.

Issues addressed: 2A (unified text utils), 5A (cosine helper)
"""

import re
import numpy as np
from typing import Set, Tuple


# ─── Unified Stop Words ──────────────────────────────────────────
# Superset of both evidence_agent and verification_agent stop words.
# These are filtered out during keyword extraction to focus on
# meaningful content words.
STOP_WORDS = {
    # Articles, prepositions, conjunctions
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'can', 'shall', 'must',
    'in', 'on', 'at', 'by', 'for', 'with', 'about', 'of', 'to',
    'from', 'and', 'or', 'but', 'not', 'as', 'if', 'so', 'than',
    # Pronouns and determiners
    'that', 'this', 'it', 'its', 'his', 'her', 'their', 'our',
    'my', 'your', 'who', 'what', 'which', 'where', 'when', 'how',
    'they', 'them', 'then', 'there', 'here', 'being', 'other',
    'each', 'both', 'such', 'same', 'most', 'many', 'much', 'well',
    'another', 'those', 'these', 'every', 'some', 'more',
    # Common adverbs / modifiers
    'got', 'get', 'gets', 'just', 'also', 'very', 'only', 'even',
    'true', 'false', 'really', 'actually', 'still', 'back',
    'already', 'around', 'however', 'though',
    # Common verbs
    'made', 'make', 'like', 'long', 'come', 'came', 'goes', 'gone',
    'take', 'took', 'give', 'gave', 'know', 'knew', 'think', 'thought',
    'look', 'want', 'tell', 'told', 'keep', 'help', 'talk', 'turn',
    'show', 'hear', 'play', 'plays', 'move', 'live', 'believe',
    'says', 'said',
    # Prepositions / conjunctions (extended)
    'against', 'became', 'become', 'between', 'during', 'through',
    'because', 'since', 'until', 'while', 'within', 'along', 'among',
    'under', 'over', 'into',
    # News/reporting context words
    'report', 'reports', 'reported', 'according', 'recently',
    'claim', 'claims', 'claimed', 'statement', 'stated', 'news',
}


# ─── Keyword Extraction ──────────────────────────────────────────

def extract_keywords(text: str) -> Set[str]:
    """
    Extract meaningful keywords from text for verification logic.

    Returns lowercase words (4+ chars) and numbers (2+ digits),
    excluding stop words. Used for entity mismatch detection
    and safety-net checks.
    """
    cleaned = re.sub(r'[^\w\s]', ' ', text.lower())
    words = set(w for w in cleaned.split() if len(w) > 3 and w not in STOP_WORDS)
    numbers = set(re.findall(r'\b\d{2,}\b', text))
    return words | numbers


def extract_content_words(text: str, min_length: int = 2) -> Set[str]:
    """
    Extract content words from text for relevance checking.

    Returns lowercase alphabetic words with length > min_length,
    excluding stop words. Used for keyword overlap and relevance
    scoring in evidence retrieval.

    Args:
        text: Input text
        min_length: Minimum word length (exclusive). Default 2 means 3+ char words.
    """
    return set(
        w.lower() for w in re.findall(r'\b[A-Za-z]+\b', text)
        if w.lower() not in STOP_WORDS and len(w) > min_length
    )


def check_relevance(claim: str, evidence_text: str, min_overlap: int = 2) -> bool:
    """
    Check if evidence is relevant to a claim based on keyword overlap.

    Args:
        claim: The claim text
        evidence_text: The evidence text to check
        min_overlap: Minimum number of shared content words required

    Returns:
        True if evidence has sufficient keyword overlap with the claim
    """
    claim_words = extract_content_words(claim)
    evidence_words = extract_content_words(evidence_text)
    overlap = claim_words & evidence_words
    return len(overlap) >= min_overlap


# ─── Similarity Functions ────────────────────────────────────────

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Returns value between -1 and 1 (typically 0-1 for embeddings).
    Returns 0.0 if either vector has zero magnitude.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def keyword_overlap_ratio(text_a: str, text_b: str) -> Tuple[Set[str], float]:
    """
    Calculate keyword overlap between two texts.

    Returns:
        (overlap_set, ratio) — shared content words and ratio
        relative to text_a's word count.
    """
    words_a = extract_content_words(text_a)
    words_b = extract_content_words(text_b)
    overlap = words_a & words_b
    ratio = len(overlap) / max(len(words_a), 1)
    return overlap, ratio
