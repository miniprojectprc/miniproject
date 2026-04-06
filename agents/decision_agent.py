"""
decision_agent.py - Final Decision Agent + Explanation Generator

Step 6.1: Final Decision Agent
    - Input: List of claim verification results (from Verification Agent)
    - Logic: Majority voting across all claims
        - Majority Contradicted → FAKE
        - Majority Supported → REAL
        - Else → UNCERTAIN
    - Output: Final verdict + explanation

Step 6.2: Explanation Generator
    - Uses LLM to generate a human-readable explanation
    - MUST cite specific sources (Wikipedia, NewsAPI outlet, RAG)
"""

from utils.llm import call_llm


def make_final_decision(verification_results: list) -> dict:
    """
    Step 6.1: Final Decision Agent — Majority Voting.

    Aggregates all claim-level verdicts and produces a final verdict
    for the entire news article using majority voting.

    Args:
        verification_results: List of dictionaries from Verification Agent,
            each containing: verdict, reasoning, evidence_used, claim

    Returns:
        Dictionary with:
        - final_verdict: "FAKE", "REAL", or "UNCERTAIN"
        - confidence: percentage of claims supporting the verdict
        - claim_results: the individual claim verdicts
        - summary: counts of each verdict type
    """

    if not verification_results:
        return {
            "final_verdict": "UNCERTAIN",
            "confidence": 0,
            "claim_results": [],
            "summary": {"supported": 0, "contradicted": 0, "uncertain": 0}
        }

    # Count verdicts
    supported = 0
    contradicted = 0
    uncertain = 0

    for result in verification_results:
        verdict = result.get("verdict", "Uncertain").lower()
        if "support" in verdict:
            supported += 1
        elif "contradict" in verdict:
            contradicted += 1
        else:
            uncertain += 1

    total = len(verification_results)

    # Majority voting logic
    # Key design: ties between supported and contradicted lean toward FAKE.
    # In fact-checking, ANY provably false claim makes the news suspicious.
    # A 1:1 split means the claim has false elements mixed with true ones,
    # which is the hallmark of misleading/fake news.
    if contradicted > 0 and contradicted >= supported and contradicted >= uncertain:
        final_verdict = "FAKE"
        confidence = round((contradicted / total) * 100)
    elif supported > contradicted and supported > uncertain:
        final_verdict = "REAL"
        confidence = round((supported / total) * 100)
    else:
        final_verdict = "UNCERTAIN"
        confidence = round((uncertain / total) * 100)

    return {
        "final_verdict": final_verdict,
        "confidence": confidence,
        "claim_results": verification_results,
        "summary": {
            "supported": supported,
            "contradicted": contradicted,
            "uncertain": uncertain
        }
    }


def generate_explanation(decision_result: dict) -> str:
    """
    Step 6.2: Explanation Generator — LLM-based with source citations.

    Uses call_llm() for centralized Ollama access.
    Passes evidence details with source names so the explanation
    cites where info came from.

    Args:
        decision_result: Output from make_final_decision()

    Returns:
        Human-readable explanation string with source citations
    """

    final_verdict = decision_result["final_verdict"]
    summary = decision_result["summary"]
    claim_results = decision_result["claim_results"]

    # Build claim details WITH source names for citation
    claim_details = []
    for i, result in enumerate(claim_results, 1):
        claim = result.get("claim", "Unknown")
        verdict = result.get("verdict", "Unknown")
        reasoning = result.get("reasoning", "No reasoning provided")

        # Get source names from evidence
        evidence_items = result.get("evidence", [])
        source_citations = []
        for ev in evidence_items[:3]:
            src = ev.get("source", "")
            ev_type = ev.get("evidence_source", "")
            if src:
                source_citations.append(f"{ev_type}: {src}")

        sources_text = ""
        if source_citations:
            sources_text = f"\n      Sources checked: {'; '.join(source_citations)}"

        claim_details.append(
            f"  Claim {i}: \"{claim}\"\n"
            f"      Verdict: {verdict}\n"
            f"      Reasoning: {reasoning}{sources_text}"
        )

    claims_block = "\n\n".join(claim_details)

    prompt = f"""You are a fact-checking assistant. Based on the analysis below, write a clear,
human-readable explanation of why the final verdict is {final_verdict}.

Final Verdict: {final_verdict}
Claims Analyzed: {summary['supported'] + summary['contradicted'] + summary['uncertain']}
- Supported (Real): {summary['supported']}
- Contradicted (Fake): {summary['contradicted']}
- Uncertain: {summary['uncertain']}

Detailed Claim Analysis:
{claims_block}

Instructions:
1. Write a 3-5 sentence explanation suitable for a general audience.
2. CITE SPECIFIC SOURCES by name (e.g., "According to Wikipedia...", "A BBC News report confirms...", "RAG database records show...").
3. Explain WHY the specific facts in the claim are true/false/uncertain.
4. Focus on the factual accuracy of names, numbers, dates, and events mentioned.
5. Be objective and factual.

Write the explanation directly, no labels or prefixes."""

    try:
        explanation = call_llm(
            prompt=prompt,
            temperature=0.3,
            max_tokens=512,
            timeout=60,
        )
        return explanation

    except ConnectionError:
        print("[ERROR] Cannot connect to Ollama for explanation generation.")
        return _fallback_explanation(decision_result)
    except TimeoutError:
        print("[ERROR] Ollama timed out during explanation generation.")
        return _fallback_explanation(decision_result)
    except Exception as e:
        print(f"[ERROR] Explanation generation failed: {str(e)[:80]}")
        return _fallback_explanation(decision_result)


def _fallback_explanation(decision_result: dict) -> str:
    """
    Generate a basic explanation without LLM (fallback).
    Used when Ollama is unavailable.
    """
    verdict = decision_result["final_verdict"]
    summary = decision_result["summary"]
    total = summary["supported"] + summary["contradicted"] + summary["uncertain"]

    explanation = f"After analyzing {total} factual claim(s): "
    explanation += f"{summary['supported']} supported, "
    explanation += f"{summary['contradicted']} contradicted, "
    explanation += f"{summary['uncertain']} uncertain. "

    if verdict == "FAKE":
        explanation += "The majority of claims were contradicted by evidence, indicating this news is likely FAKE."
    elif verdict == "REAL":
        explanation += "The majority of claims were supported by evidence, indicating this news is likely REAL."
    else:
        explanation += "There was insufficient or mixed evidence to make a definitive determination."

    return explanation


# ==================== TEST ====================

if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print("\n" + "=" * 60)
    print("DECISION AGENT TEST")
    print("=" * 60)

    test_cases = [
        {
            "name": "Mostly Fake News",
            "results": [
                {"claim": "Jawaharlal Nehru is the president of Pakistan", "verdict": "Contradicted",
                 "reasoning": "Nehru was PM of India, not president of Pakistan", "evidence_used": ["India gained independence..."]},
                {"claim": "Pakistan was founded in 1900", "verdict": "Contradicted",
                 "reasoning": "Pakistan was founded in 1947", "evidence_used": ["Pakistan gained independence in 1947..."]},
            ]
        },
        {
            "name": "Real News",
            "results": [
                {"claim": "India got independence in 1947", "verdict": "Supported",
                 "reasoning": "Confirmed by historical records", "evidence_used": ["India gained independence..."]},
                {"claim": "Nehru was the first PM of India", "verdict": "Supported",
                 "reasoning": "Confirmed by historical records", "evidence_used": ["Jawaharlal Nehru became the first PM..."]},
            ]
        },
    ]

    for case in test_cases:
        print(f"\n--- Test: {case['name']} ---")
        decision = make_final_decision(case["results"])
        print(f"  Final Verdict: {decision['final_verdict']}")
        print(f"  Confidence: {decision['confidence']}%")
        explanation = generate_explanation(decision)
        print(f"  Explanation: {explanation[:200]}...")
