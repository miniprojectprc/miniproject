"""
controller.py - Agent Controller (Orchestrator)

Hybrid Pipeline (Multi-Claim + Debate-Lite):
    1. Receive news text
    2. Extract individual claims from the text
    3. For EACH claim: retrieve evidence + self-debate verification
    4. Combine all per-claim verdicts into final overall verdict
    5. Use majority verdict (with "Contradicted" weighted higher — one fake = fake)

Inspired by Debate-to-Detect (Han et al., EMNLP 2025).

Speed optimizations:
    - Single self-debate call per claim (not 3 separate LLM calls)
    - Skip claim extraction for short inputs
    - Evidence retrieval: Wiki+NewsAPI in parallel
    - Result cache for instant repeat queries
"""

from collections import OrderedDict
from agents.claim_agent import extract_claims
from agents.evidence_agent import EvidenceAgent
from agents.verification_agent import debate_verify
from utils.llm import call_llm


class AgentController:
    """
    Agent Controller — Orchestrates the multi-agent pipeline.

    Hybrid approach: splits text into claims, verifies EACH claim
    via adversarial debate, then combines verdicts.

    Includes bounded result cache for instant repeat queries.
    """

    _CACHE_MAX_SIZE = 20

    def __init__(self):
        """Initialize the controller and its agents."""
        print("\n[Controller] Initializing Agent Controller...")
        self.evidence_agent = EvidenceAgent()
        self._cache = OrderedDict()
        print("[Controller] Agent Controller ready!\n")

    def _normalize_text(self, text: str) -> str:
        """
        Auto-correct spelling and grammar mistakes in user input.

        Uses a fast LLM call to fix typos (e.g. "Mesi" → "Messi",
        "Worlcup" → "World Cup") WITHOUT changing factual meaning.
        This ensures evidence retrieval searches for the correct terms.

        Returns the corrected text, or the original if LLM fails.
        """
        try:
            prompt = (
                "Fix ONLY spelling and grammar errors in the following text. "
                "Do NOT change any facts, names, numbers, dates, or meaning. "
                "Do NOT add any extra information or commentary. "
                "Return ONLY the corrected text, nothing else.\n\n"
                f"Text: {text}"
            )
            corrected = call_llm(
                prompt=prompt,
                system="You are a spell-checker. Fix typos and grammar only. Never change facts or meaning. Return only the corrected text.",
                temperature=0.0,
                max_tokens=300,
                timeout=15,
            )
            corrected = corrected.strip().strip('"').strip("'")

            # Safety: if LLM returned something wildly different or empty, keep original
            if not corrected or len(corrected) < len(text) * 0.3 or len(corrected) > len(text) * 3:
                return text

            if corrected.lower() != text.lower():
                print(f"[Controller] Auto-corrected: \"{text[:60]}\" → \"{corrected[:60]}\"")
            return corrected

        except Exception as e:
            print(f"[Controller] Spell-check skipped ({str(e)[:40]})")
            return text

    def process_news(self, news_text: str) -> dict:
        """
        Process news text through the Hybrid Multi-Claim Debate pipeline.

        0. Auto-correct spelling/grammar mistakes
        1. Extract claims from the input text
        2. For each claim: retrieve evidence + self-debate
        3. Combine verdicts (one fake claim = overall FAKE)

        Args:
            news_text: The news text to verify

        Returns:
            Dictionary with verdict, evidence, claims, debate arguments
        """

        if not news_text or not news_text.strip():
            return {
                "claims": [],
                "verification_results": [],
                "final_verdict": "UNCERTAIN",
                "confidence": 0,
                "summary": {"supported": 0, "contradicted": 0, "uncertain": 0},
                "explanation": "No news text was provided for verification."
            }

        # ═══ STEP 0: AUTO-CORRECT SPELLING/GRAMMAR ═══
        news_text = self._normalize_text(news_text.strip())

        # Check cache for instant repeat queries
        cache_key = news_text.strip().lower()
        if cache_key in self._cache:
            print("[Controller] Cache hit — returning cached result")
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        # ═══ STEP 1: EXTRACT CLAIMS ═══
        sentence_count = news_text.count('.') + news_text.count('!') + news_text.count('?')
        is_short = sentence_count <= 2 or len(news_text.strip()) < 200

        if is_short:
            claims = [news_text.strip()]
            print(f"[Controller] Short input — using as single claim")
        else:
            print("[Controller] Step 1: Extracting claims...")
            claims = extract_claims(news_text)
            if not claims:
                claims = [news_text.strip()]
            print(f"[Controller] Extracted {len(claims)} claims")

        # ═══ STEP 2: PER-CLAIM EVIDENCE + DEBATE ═══
        verification_results = []

        for i, claim in enumerate(claims):
            print(f"\n[Controller] Claim {i+1}/{len(claims)}: \"{claim[:60]}...\"")

            # 2a. Retrieve evidence for this specific claim
            print(f"[Controller]   Retrieving evidence...")
            raw_evidence = self.evidence_agent.retrieve_evidence(claim)

            # Filter: only use evidence that is actually relevant (score >= 0.55)
            # Low-score evidence that just shares a keyword shouldn't affect the verdict
            MIN_EVIDENCE_SCORE = 0.55
            evidence = [e for e in raw_evidence if e.get("score", 0) >= MIN_EVIDENCE_SCORE]
            if not evidence and raw_evidence:
                # If all evidence is low-score, keep the best one as context
                best = max(raw_evidence, key=lambda e: e.get("score", 0))
                if best.get("score", 0) >= 0.45:
                    evidence = [best]


            print(f"[Controller]   {len(raw_evidence)} retrieved, {len(evidence)} relevant (>={MIN_EVIDENCE_SCORE})")

            # 2b. Debate-verify this claim (only with relevant evidence)
            print(f"[Controller]   Debate verification...")
            debate_result = debate_verify(claim, evidence)

            verdict = debate_result["verdict"]

            verification_results.append({
                "claim": claim,
                "verdict": verdict,
                "reasoning": debate_result["reasoning"],
                "evidence_used": debate_result["evidence_used"],
                "evidence": evidence,
                "advocate_argument": debate_result.get("advocate_argument", ""),
                "skeptic_argument": debate_result.get("skeptic_argument", ""),
            })

            print(f"[Controller]   Verdict: {verdict}")

        # ═══ STEP 3: COMBINE VERDICTS (delegated to decision_agent) ═══
        from agents.decision_agent import make_final_decision, generate_explanation

        decision = make_final_decision(verification_results)
        final_verdict = decision["final_verdict"]
        confidence = decision["confidence"]

        # Generate LLM explanation (falls back to template if LLM fails)
        try:
            explanation = generate_explanation(decision)
        except Exception:
            explanation = f"Verdict: {final_verdict}. {decision['summary']}"

        print(f"\n[Controller] Pipeline complete! {decision['summary']}")
        print(f"[Controller] Final verdict: {final_verdict} ({confidence}%)")

        final_result = {
            "claims": claims,
            "verification_results": verification_results,
            "final_verdict": final_verdict,
            "confidence": confidence,
            "summary": decision["summary"],
            "explanation": explanation,
        }

        # Store in cache (bounded LRU)
        if len(self._cache) >= self._CACHE_MAX_SIZE:
            self._cache.popitem(last=False)
        self._cache[cache_key] = final_result

        return final_result


# ==================== TEST ====================

if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print("\n" + "=" * 60)
    print("AGENT CONTROLLER TEST (HYBRID MULTI-CLAIM + DEBATE)")
    print("=" * 60)

    controller = AgentController()

    tests = [
        "Messi won the 2022 World Cup with Portugal.",
        "India got independence in 1947.",
        "Jawaharlal Nehru is the president of Pakistan.",
    ]

    for test in tests:
        print(f"\n{'─' * 60}")
        print(f"Input: \"{test}\"")
        result = controller.process_news(test)
        print(f"  Final Verdict: {result['final_verdict']}")
        print(f"  Confidence: {result['confidence']}%")
        print(f"  Summary: {result['summary']}")
        print(f"  Explanation: {result['explanation'][:200]}...")
