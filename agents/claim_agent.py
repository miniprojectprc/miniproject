"""
claim_agent.py - Claim Extraction Agent

Extracts factual claims from news text using Ollama LLM.
Uses qwen3:8b with /nothink system prompt for speed.
Fallback: raw input used as single claim if LLM fails.
"""

import re
from utils.llm import call_llm


def extract_claims(news_text):
    """
    Extract factual claims from news text using Ollama LLM.

    Uses call_llm() for centralized Ollama access with
    proper error handling and think-tag cleanup.
    Fallback: raw input used as single claim if LLM fails.
    """

    prompt = f"""Extract the factual claims from this news text. Return ONLY a numbered list.

News text:
{news_text}

Return format (numbered list only, no other text):
1. [first factual claim]
2. [second factual claim]"""

    try:
        output = call_llm(
            prompt=prompt,
            temperature=0.3,
            max_tokens=512,
            timeout=60,
        )

    except ConnectionError:
        print("[ERROR] Cannot connect to Ollama.")
        return [news_text.strip()] if news_text.strip() else []
    except TimeoutError:
        print("[ERROR] Ollama request timed out.")
        return [news_text.strip()] if news_text.strip() else []
    except Exception as e:
        print(f"[ERROR] Claim extraction failed: {str(e)[:80]}")
        return [news_text.strip()] if news_text.strip() else []

    # Clean markdown bold/italic markers
    output = re.sub(r'\*\*([^*]+)\*\*', r'\1', output)
    output = re.sub(r'\*([^*]+)\*', r'\1', output)

    claims = []
    for line in output.split("\n"):
        line = line.strip()
        if not line:
            continue

        # Try numbered list: "1. claim" or "1) claim"
        m = re.match(r'^\d+[\.\\)]\s*(.+)', line)
        if m:
            claim_text = m.group(1).strip()
            if claim_text and len(claim_text) > 5:
                claims.append(claim_text)
            continue

        # Try bullet/dash: "- claim" or "* claim" or "• claim"
        m = re.match(r'^[\-\*•]\s+(.+)', line)
        if m:
            claim_text = m.group(1).strip()
            if claim_text and len(claim_text) > 5:
                claims.append(claim_text)
            continue

    # CRITICAL FALLBACK: If parser found nothing, use raw input as a claim
    if not claims:
        raw = news_text.strip()
        if raw and len(raw) > 5:
            print(f"[ClaimAgent] Parser returned 0 claims — using raw input as fallback claim")
            claims = [raw]

    return claims
