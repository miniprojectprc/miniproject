"""
utils/llm.py — Centralized LLM interface.

Supports two backends:
  1. GROQ API (cloud, free tier) — for public deployment
  2. Ollama (local) — for local development

Set environment variable:
  GROQ_API_KEY=your_key_here   → uses Groq (recommended for deployment)
  (no key set)                  → falls back to Ollama localhost

Get a free Groq API key at: https://console.groq.com
"""

import os
import requests

# ─── Configuration ────────────────────────────────────────────────

# Groq API settings
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

# Ollama fallback (local dev)
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")

# Auto-detect which backend to use
USE_GROQ = bool(GROQ_API_KEY)

print(f"[LLM] Backend: {'Groq API (' + GROQ_MODEL + ')' if USE_GROQ else 'Ollama (' + OLLAMA_MODEL + ')'}")


def clean_think_tags(text: str) -> str:
    """Remove <think>...</think> tags from LLM output."""
    if "<think>" in text:
        parts = text.split("</think>")
        if len(parts) > 1:
            return parts[-1].strip()
        return text.split("<think>")[0].strip()
    return text


def _call_groq(prompt: str, system: str, temperature: float, max_tokens: int, timeout: int) -> str:
    """Call Groq cloud API (OpenAI-compatible)."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Cannot connect to Groq API. Check your internet connection.")
    except requests.exceptions.Timeout:
        raise TimeoutError(f"Groq API request timed out after {timeout}s")

    if response.status_code == 401:
        raise RuntimeError("Groq API: Invalid API key. Set GROQ_API_KEY environment variable.")
    if response.status_code == 429:
        raise RuntimeError("Groq API: Rate limit hit. Wait a moment and try again.")
    if response.status_code != 200:
        raise RuntimeError(f"Groq API error (HTTP {response.status_code}): {response.text[:200]}")

    try:
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()
        return clean_think_tags(text)
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Groq API returned unexpected format: {str(e)}")


def _call_ollama(prompt: str, system: str, temperature: float, max_tokens: int, timeout: int) -> str:
    """Call local Ollama instance."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            },
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_URL}. "
            "For public deployment, set GROQ_API_KEY environment variable."
        )
    except requests.exceptions.Timeout:
        raise TimeoutError(f"Ollama request timed out after {timeout}s")

    if response.status_code != 200:
        try:
            error_detail = response.json().get("error", response.text[:200])
        except Exception:
            error_detail = response.text[:200]
        raise RuntimeError(f"Ollama error (HTTP {response.status_code}): {error_detail}")

    try:
        data = response.json()
    except Exception:
        raise RuntimeError("Ollama returned invalid JSON")

    if "response" not in data:
        error_msg = data.get("error", "Unknown error — no 'response' key in output")
        raise RuntimeError(f"Ollama error: {error_msg}")

    return clean_think_tags(data["response"].strip())


def call_llm(
    prompt: str,
    system: str = "",
    temperature: float = 0.3,
    max_tokens: int = 512,
    timeout: int = 60,
    model: str = None,  # ignored — model set via env vars
) -> str:
    """
    Call LLM and return cleaned response text.

    Automatically uses Groq API if GROQ_API_KEY is set,
    otherwise falls back to local Ollama.

    Args:
        prompt: The prompt to send
        system: Optional system prompt
        temperature: Sampling temperature (0.0 = deterministic)
        max_tokens: Maximum tokens to generate
        timeout: Request timeout in seconds

    Returns:
        Cleaned response text
    """
    if USE_GROQ:
        return _call_groq(prompt, system, temperature, max_tokens, timeout)
    else:
        return _call_ollama(prompt, system, temperature, max_tokens, timeout)


def call_llm_vision(
    image_b64: str,
    prompt: str,
    mime_type: str = "image/jpeg",
    temperature: float = 0.1,
    max_tokens: int = 512,
    timeout: int = 30,
) -> str:
    """
    Call LLM with an image (vision) — Groq only.

    Uses the same Groq API key and model as call_llm().
    Groq's LLaMA 4 Scout supports multimodal (text + image) input.

    Args:
        image_b64: Base64-encoded image data
        prompt: Text prompt to send alongside the image
        mime_type: MIME type of the image (e.g., "image/jpeg", "image/png")
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        timeout: Request timeout in seconds

    Returns:
        Cleaned response text

    Raises:
        RuntimeError: If Groq API is unavailable or returns an error
    """
    if not USE_GROQ:
        raise RuntimeError(
            "Vision requires Groq API. Set GROQ_API_KEY environment variable."
        )

    try:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:{mime_type};base64,{image_b64}"
                        }}
                    ]
                }],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Cannot connect to Groq API for vision request.")
    except requests.exceptions.Timeout:
        raise TimeoutError(f"Groq Vision request timed out after {timeout}s")

    if response.status_code == 401:
        raise RuntimeError("Groq API: Invalid API key.")
    if response.status_code == 429:
        raise RuntimeError("Groq API: Rate limit hit.")
    if response.status_code != 200:
        raise RuntimeError(f"Groq Vision error (HTTP {response.status_code}): {response.text[:200]}")

    try:
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()
        return clean_think_tags(text)
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Groq Vision returned unexpected format: {str(e)}")
