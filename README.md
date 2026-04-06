# 🛡️ VERIDEX — Agent-Based Fake News Detection

**Multi-Agent AI Platform using RAG, Adversarial Debate, and Programmatic Validation**

> Inspired by the *Debate-to-Detect* framework (Han et al., EMNLP 2025)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Detailed Module Breakdown](#-detailed-module-breakdown)
  - [Flask Web Application (app.py)](#1-flask-web-application-apppy)
  - [Agent Controller (agents/controller.py)](#2-agent-controller-agentscontrollerpy)
  - [Claim Extraction Agent (agents/claim_agent.py)](#3-claim-extraction-agent-agentsclaim_agentpy)
  - [Evidence Retrieval Agent (agents/evidence_agent.py)](#4-evidence-retrieval-agent-agentsevidence_agentpy)
  - [Verification Agent (agents/verification_agent.py)](#5-verification-agent--debate-lite-agentsverification_agentpy)
  - [Decision Agent (agents/decision_agent.py)](#6-decision-agent-agentsdecision_agentpy)
  - [RAG: Embedding Model (rag/embeddings.py)](#7-rag-embedding-model-ragembeddingspy)
  - [RAG: Vector Store (rag/vector_store.py)](#8-rag-vector-store-ragvector_storepy)
  - [LLM Interface (utils/llm.py)](#9-llm-interface-utilsllmpy)
  - [Text Utilities (utils/text.py)](#10-text-utilities-utilstextpy)
  - [OCR Pipeline](#11-ocr-pipeline)
- [Data Flow](#-data-flow)
- [API Endpoints](#-api-endpoints)
- [Database Design](#-database-design)
- [Getting Started](#-getting-started)
- [Docker Deployment](#-docker-deployment)
- [Environment Variables](#-environment-variables)
- [Performance](#-performance)
- [Security](#-security)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 🔍 Overview

VERIDEX is an intelligent fake news detection platform that processes a user-submitted news claim (text or screenshot) through a **four-agent AI pipeline** and returns a transparent, evidence-backed verdict of **FAKE**, **REAL**, or **UNCERTAIN**.

The system works by:
1. **Extracting** discrete factual claims from the input.
2. **Retrieving** evidence from three independent sources (local FAISS database, Wikipedia API, NewsAPI).
3. **Debating** each claim's truthfulness using an adversarial Advocate/Skeptic/Judge paradigm.
4. **Aggregating** per-claim verdicts via contradiction-weighted majority voting.
5. **Generating** a human-readable explanation with cited sources.

### Target Users

| User Type | Use Case |
|---|---|
| General Public | Verify viral social media claims before sharing |
| Journalists | Quick fact-check against multiple evidence sources |
| Researchers | Study multi-agent AI architectures for misinformation detection |
| Students | Academic demonstration of NLP, RAG, and adversarial reasoning |

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Multi-Agent Pipeline** | Four specialized AI agents (Claim, Evidence, Verification, Decision) orchestrated by a central controller |
| **RAG-Powered Evidence** | FAISS vector database with `all-MiniLM-L6-v2` sentence-transformer embeddings (384-dim) for sub-millisecond semantic search |
| **Adversarial Debate** | LLM-driven *Debate-Lite* — single self-debate call where the model argues both sides then judges (3× faster than sequential) |
| **Multi-Source Evidence** | Combines local RAG, Wikipedia API, and NewsAPI — retrieves in parallel via `ThreadPoolExecutor` |
| **Image-to-Text OCR** | 3-tier fallback chain: Groq Vision (LLaMA 4 Scout) → Gemini Vision → Ollama minicpm-v → Surya OCR → EasyOCR |
| **Programmatic Safety Net** | Entity mismatch + role mismatch detectors catch factual errors that LLMs miss (160+ non-entity word exclusions) |
| **Dual LLM Backend** | Groq API (cloud, free tier) for deployment or Ollama (local) for development — auto-detected via environment variable |
| **Result Caching** | Bounded LRU cache (20 entries) for instant repeat queries |
| **Dossier-Style UI** | Flask web interface with cinematic loading animations and verification history |

---

## 🏗️ Architecture

VERIDEX uses a **Modular Monolith with Agent-Based Pipeline** architecture. A single Flask application internally orchestrates a sequence of self-contained Python agent modules, each with clear input/output contracts.

```
┌─────────────────────────────────────────────────────────────────┐
│                        FLASK WEB APP                            │
│                       (app.py, port 5000)                       │
├─────────────┬───────────────────────────────────────────────────┤
│   OCR       │              AGENT CONTROLLER                     │
│  Pipeline   │            (agents/controller.py)                 │
│             │                                                   │
│  Groq  ──┐  │   ┌──────────┐   ┌──────────┐   ┌──────────┐    │
│  Gemini ─┤  │   │  CLAIM   │──→│ EVIDENCE │──→│  VERIFY  │    │
│  Ollama ─┤──│──→│  AGENT   │   │  AGENT   │   │  AGENT   │    │
│  Surya  ─┤  │   └──────────┘   └────┬─────┘   └────┬─────┘    │
│  EasyOCR─┘  │                       │               │          │
│             │              ┌────────┼────────┐      │          │
│             │              │        │        │      │          │
│             │           ┌──▼──┐ ┌───▼──┐ ┌──▼──┐   │          │
│             │           │FAISS│ │ WIKI │ │NEWS │   │          │
│             │           │ RAG │ │ API  │ │ API │   │          │
│             │           └─────┘ └──────┘ └─────┘   │          │
│             │                                       │          │
│             │                              ┌────────▼────────┐ │
│             │                              │  DECISION AGENT │ │
│             │                              │  (Majority Vote │ │
│             │                              │  + Explanation)  │ │
│             │                              └─────────────────┘ │
├─────────────┴───────────────────────────────────────────────────┤
│                        LLM BACKEND                              │
│           Groq API (cloud) OR Ollama (localhost:11434)           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Web Framework** | Flask 2.3+ | HTTP routing, templating, file upload handling |
| **LLM (Cloud)** | Groq API — LLaMA 4 Scout 17B | Text generation, debate reasoning, claim extraction |
| **LLM (Local)** | Ollama — gemma3:4b | Local development alternative to Groq |
| **Embeddings** | sentence-transformers (`all-MiniLM-L6-v2`) | 384-dim dense vector encoding for semantic search |
| **Vector DB** | FAISS (`faiss-cpu`) | Sub-millisecond cosine similarity search |
| **Wikipedia** | `wikipedia-api` + OpenSearch REST | Factual evidence from encyclopedia |
| **News** | NewsAPI (`newsapi-python`) | Real-time news article retrieval |
| **OCR (Cloud)** | Groq Vision, Gemini Vision API | Image-to-text extraction from screenshots |
| **OCR (Local)** | Ollama minicpm-v, Surya, EasyOCR | Fallback OCR chain for local development |
| **Templating** | Jinja2 | Server-side HTML rendering |
| **Config** | python-dotenv | Environment variable loading from `.env` |
| **Deployment** | Docker, Gunicorn | Containerized production deployment |
| **Language** | Python 3.10+ | Core application language |

---

## 📁 Project Structure

```
veridex/
├── app.py                          # Flask web application (entry point)
├── agents/
│   ├── __init__.py
│   ├── controller.py               # Agent orchestrator (pipeline coordinator)
│   ├── claim_agent.py              # Claim extraction agent
│   ├── evidence_agent.py           # Evidence retrieval agent (RAG + APIs)
│   ├── verification_agent.py       # Debate-Lite verification agent
│   └── decision_agent.py           # Final verdict aggregation agent
├── rag/
│   ├── __init__.py
│   ├── embeddings.py               # Sentence-transformer embedding model
│   └── vector_store.py             # FAISS vector database wrapper
├── utils/
│   ├── __init__.py
│   ├── llm.py                      # Centralized LLM interface (Groq/Ollama)
│   ├── text.py                     # Shared NLP utilities (stop words, similarity)
│   └── ocr.py                      # OCR utility stub
├── data/
│   ├── documents/                  # Source JSON files for knowledge base
│   │   ├── expanded_facts.json     # 28.6 KB — expanded factual evidence corpus
│   │   ├── fact_checks.json        # 12.5 KB — curated fact-check records
│   │   └── research_dataset_facts.json  # 16.3 KB — research dataset facts
│   └── vector_db/                  # Persisted FAISS index + document metadata
│       ├── index.faiss             # Binary FAISS index file
│       └── documents.json          # Parallel document metadata
├── templates/
│   ├── base.html                   # Base layout template
│   ├── index.html                  # Home page (claim input form)
│   ├── result.html                 # Verdict display (dossier view)
│   ├── history.html                # Verification history page
│   └── error.html                  # Error display page
├── static/
│   └── js/                         # Client-side JavaScript
├── uploads/                        # Temporary upload directory (auto-cleaned)
├── tests/                          # Test suite
├── docs/                           # Additional documentation
├── diagrams/                       # Architecture diagrams
├── .env.example                    # Environment variable template
├── .gitignore                      # Git ignore rules
├── .dockerignore                   # Docker build ignore rules
├── Dockerfile                      # Docker image definition
├── docker-compose.yml              # Docker Compose orchestration
├── requirements.txt                # Python dependencies
├── SYSTEM_DESIGN.md                # Detailed system design document
└── SYSTEM_MODELING_AND_ARCHITECTURE.md  # Architecture modeling document
```

---

## 🔬 Detailed Module Breakdown

### 1. Flask Web Application (`app.py`)

The main entry point of the application. A Flask server that handles HTTP requests, dispatches OCR processing for image uploads, invokes the multi-agent pipeline, and renders Jinja2 templates.

**Key Responsibilities:**
- Routes: `GET /` (home), `POST /verify` (claim verification), `GET /history`, `GET /dossier/<id>`
- File upload validation: extension whitelist (`png`, `jpg`, `jpeg`, `webp`, `bmp`, `gif`), 10 MB size cap
- OCR dispatch: calls `_vlm_ocr()` → `_easyocr_fallback()` for image inputs
- Pipeline invocation: `controller.process_news(news_text)`
- Dossier management: generates unique IDs (format `VRX-XXXX-ALPHA`), stores in bounded history list (max 50)
- UI timing: enforces minimum 10-second delay for cinematic loading animations
- Uploaded files are deleted immediately after OCR processing (security)

**Startup Sequence:**
1. Load `.env` via `python-dotenv`
2. Set working directory to project root
3. Create Flask app with secret key and upload config
4. Initialize `AgentController` (triggers FAISS index loading — slow, one-time)
5. Server listens on `0.0.0.0:5000`

```python
# Initialization (happens once at startup)
controller = AgentController()  # Loads FAISS index, embedding model
```

---

### 2. Agent Controller (`agents/controller.py`)

The **central orchestrator** that coordinates the entire multi-agent pipeline. Implements the Hybrid Multi-Claim + Debate-Lite approach.

**Pipeline Steps:**

| Step | Action | Detail |
|---|---|---|
| **0** | Cache Check | Normalized LRU lookup (`OrderedDict`, max 20 entries) — returns instantly on cache hit |
| **1** | Claim Extraction | If input is short (< 200 chars or ≤ 2 sentences) → use as single claim. Otherwise, call `extract_claims()` via LLM |
| **2a** | Evidence Retrieval | For each claim: `evidence_agent.retrieve_evidence(claim)` → FAISS + Wikipedia + NewsAPI |
| **2b** | Evidence Filtering | Only evidence with score ≥ 0.55 is used. If all evidence is below threshold, the best item ≥ 0.45 is kept |
| **2c** | Debate Verification | `debate_verify(claim, evidence)` — adversarial LLM reasoning + programmatic safety net |
| **3** | Verdict Aggregation | `make_final_decision()` — majority voting with contradiction bias |
| **4** | Explanation | `generate_explanation()` — LLM-generated human-readable summary with source citations |
| **5** | Cache Store | Result stored in bounded LRU cache (oldest evicted if full) |

**Key Design Decisions:**
- **Short-input bypass**: Claims under 200 chars or with ≤ 2 sentences skip the claim extraction LLM call entirely. This saves ~3 seconds for typical single-claim inputs.
- **Contradiction bias**: ANY contradicted claim results in an overall FAKE verdict. In fact-checking, one provably false element makes the whole piece suspicious.
- **Evidence score threshold**: A minimum score of 0.55 prevents irrelevant evidence from influencing the debate. This was tuned to eliminate false positives from keyword-only matches.

---

### 3. Claim Extraction Agent (`agents/claim_agent.py`)

Extracts discrete factual claims from multi-sentence input text using LLM-powered NLP.

**How It Works:**
1. Sends a prompt to the LLM asking for a numbered list of factual claims
2. Parses the LLM output using regex to extract claims from:
   - Numbered lists: `1. claim` or `1) claim`
   - Bullet lists: `- claim`, `* claim`, `• claim`
3. Filters out claims shorter than 5 characters
4. Cleans markdown formatting (`**bold**`, `*italic*`) from LLM output

**Fallback Chain:**
- If LLM fails (connection error, timeout, parse error) → uses the raw input as a single claim
- If regex parser finds zero claims → uses raw input as fallback

**LLM Parameters:**
```
Temperature: 0.3 (slightly creative for extraction)
Max Tokens: 512
Timeout: 60 seconds
```

---

### 4. Evidence Retrieval Agent (`agents/evidence_agent.py`)

The largest module (703 lines). Retrieves and ranks relevant evidence from three independent sources, then merges, deduplicates, and returns the top 10 results.

**Three Evidence Sources:**

#### 4a. FAISS RAG Search (Local, Synchronous)
- Embeds the claim into a 384-dim vector using `all-MiniLM-L6-v2`
- Searches the FAISS `IndexFlatIP` index (inner product on L2-normalized vectors = cosine similarity)
- Returns top-5 results above the `THRESHOLD_LOW` (0.50) score
- Applies keyword relevance check: results below `THRESHOLD_HIGH` (0.60) must also pass keyword overlap

#### 4b. Wikipedia API Search (Network, Parallel)
- **Smart search term extraction** from claims:
  - Priority 1: Proper noun groups (e.g., "Albert Einstein") — matches Wikipedia titles
  - Priority 2: Topic phrases (multi-word concepts like "Turing test")
  - Priority 3: Key content words (fallback)
  - Handles name connectors: `van`, `von`, `de`, `del`, `la`, etc.
- Fetches Wikipedia pages via `wikipedia-api` library
- Falls back to OpenSearch API if direct page lookup fails
- Limits summary to 500 characters
- Skips disambiguation pages (`"may refer to"` detection)
- Applies confidence penalty of 0.08 (Wikipedia is less specific than curated RAG)
- Applies keyword overlap boost of 0.08 when ≥ 50% keyword overlap
- Rate limited to 0.2s between API calls (Wikimedia policy)
- Stops early if a result scores ≥ `THRESHOLD_MEDIUM` (0.45)

#### 4c. NewsAPI Search (Network, Parallel)
- Extracts search keywords from the claim:
  - Cleans VLM OCR formatting artifacts (`**Title:**`, markdown headers)
  - Separates entity words (short, likely proper nouns) from topic words
  - Builds query: max 3 keywords (2 entities + 1 topic)
- Calls `https://newsapi.org/v2/everything` with relevancy sorting
- Processes up to 5 articles per query
- Removes `[+XXXX chars]` truncation markers from NewsAPI content
- Requires minimum 2 keyword overlap with claim
- Minimum cosine similarity threshold of 0.20
- Confidence penalty of 0.05 (lower than Wikipedia — news is often more specific)
- Keyword overlap boost of 0.06 when ≥ 30% overlap
- Appends source name and publication date to evidence text

**Parallel Execution (Issue 13B):**
```python
with ThreadPoolExecutor(max_workers=2) as executor:
    wiki_future = executor.submit(self._search_wikipedia, claim, claim_embedding)
    news_future = executor.submit(self._search_newsapi, claim, claim_embedding)
```
Wikipedia and NewsAPI searches run simultaneously while RAG runs synchronously first (since it's in-memory and nearly instant).

**Performance Optimization (Issue 5A):**
The claim embedding is computed **once** and passed to all three search methods, avoiding redundant embedding computation.

**Deduplication:**
Results are deduplicated by comparing the first 100 characters (lowercase) of each evidence text. The final merged list is sorted by score (highest first) and capped at 10 items.

**Similarity Thresholds:**
```
THRESHOLD_HIGH   = 0.60  (strong match — bypass keyword check)
THRESHOLD_MEDIUM = 0.45  (good enough — stop Wikipedia search)
THRESHOLD_LOW    = 0.50  (minimum for RAG results)
```

---

### 5. Verification Agent — Debate-Lite (`agents/verification_agent.py`)

The core intelligence module (577 lines). Implements adversarial debate-based fact verification inspired by the *Debate-to-Detect* framework.

**Debate-Lite Process (Single LLM Call):**

Instead of three separate LLM calls (Advocate → Skeptic → Judge), VERIDEX uses a **single self-debate call** where the LLM is asked to fact-check the claim against evidence, internally consider both sides, and deliver a verdict. This is 3× faster while maintaining adversarial reasoning quality.

```
Prompt Structure:
  1. Present the CLAIM
  2. Present the EVIDENCE (cleaned, with source labels and relevance scores)
  3. Ask LLM to check for: wrong facts, misleading certainty, wrong entities, sensationalism
  4. Request: Verdict (Supported/Contradicted/Uncertain) + Reasoning (1-2 sentences)
```

**LLM Parameters:**
```
Temperature: 0.1 (near-deterministic for consistent verdicts)
Max Tokens: 200
Timeout: 90 seconds
```

**Verdict Parsing:**
- Primary: regex match for `Verdict: Supported|Contradicted|Uncertain`
- Fallback: keyword signal counting — compares counts of contradiction signals (`false`, `fake`, `misleading`, `incorrect`, etc.) vs. support signals (`true`, `correct`, `confirmed`, etc.)
- Also captures Advocate/Skeptic arguments if present in output

**LLM Fallback:**
If the debate prompt fails entirely, a simpler yes/no prompt is tried:
```
"Is this claim true or false based on the evidence?"
→ "Answer with just: TRUE, FALSE, or UNCERTAIN and a brief reason."
```

**Evidence Pre-processing:**
- Truth labels are **stripped** from evidence text before sending to LLM (e.g., `"This is TRUE."` is removed). This prevents the LLM from simply parroting ground-truth labels instead of reasoning.
- Pattern removal via regex: `This is TRUE/FALSE/verified/correct.`

**Programmatic Safety Net (Post-LLM Validation):**

After the LLM returns its verdict, VERIDEX runs two layers of programmatic checking:

#### Layer 1: Uncertain Override (`_safety_net`)
Only triggered when the LLM says "Uncertain". Checks if evidence clearly supports or contradicts:
- **Contradiction checks**: Entity mismatch detection, explicit false markers (`"is false"`, `"is a myth"`, `"has been debunked"`)
- **Support checks**: High keyword overlap (≥ 60%) + medium relevance (≥ 0.45), or moderate keyword overlap (≥ 40%) + high relevance (≥ 0.60)

#### Layer 2: Supported Validation (Always Runs)
When the verdict is "Supported" (whether from LLM or safety net), two detectors validate it:

**Entity Mismatch Detector (`_detect_entity_mismatch`):**
- Extracts proper nouns from claim and evidence (capitalized words, 3+ lowercase chars)
- Filters out 160+ non-entity capitalized words (months, directions, titles, demonyms, common English words, Bollywood/sports/business terms)
- Conservative triggering: requires BOTH sides to have unique entities AND shared topic context (≥ 2 overlapping keywords)
- If entities share ANY common proper nouns → skip (same topic, let LLM decide)
- Example: Claim says "Messi...Portugal" but evidence says "Argentina" → CONTRADICTED

**Role Mismatch Detector (`_detect_role_mismatch`):**
- Looks for `"with/for [Entity]"` patterns in the claim
- Searches evidence for winner/player/team patterns via regex
- If evidence shows a different entity in that role → CONTRADICTED
- Example: Claim says `"won with France"` but evidence says `"Argentina won"` → CONTRADICTED

```python
# Override flow:
if verdict == "Supported":
    if _detect_entity_mismatch(claim, evidence):
        verdict = "Contradicted"  # OVERRIDE
    elif _detect_role_mismatch(claim, evidence):
        verdict = "Contradicted"  # OVERRIDE
```

---

### 6. Decision Agent (`agents/decision_agent.py`)

Aggregates per-claim verdicts into a final overall verdict and generates a human-readable explanation.

**Majority Voting Logic:**

```python
if contradicted > 0 and contradicted >= supported and contradicted >= uncertain:
    final_verdict = "FAKE"       # Any provably false claim → FAKE
elif supported > contradicted and supported > uncertain:
    final_verdict = "REAL"       # Clear majority supported → REAL
else:
    final_verdict = "UNCERTAIN"  # Mixed or insufficient evidence
```

**Key Design: Contradiction Bias**
- Ties between supported and contradicted lean toward **FAKE** (`contradicted >= supported`)
- Rationale: In fact-checking, a 1:1 split means the claim mixes true and false elements — the hallmark of misleading/fake news

**Confidence Score:**
- Calculated as the percentage of claims matching the majority verdict
- Example: 2/3 claims contradicted → confidence = 67%

**Explanation Generation:**
1. Builds a detailed claim analysis block with source citations for each claim
2. Sends to LLM with instructions to:
   - Write 3-5 sentences for a general audience
   - Cite specific sources by name (e.g., "According to Wikipedia...", "A BBC News report confirms...")
   - Explain why specific facts are true/false/uncertain
   - Focus on names, numbers, dates, events
3. **Fallback**: If LLM is unavailable, generates a template-based explanation:
   ```
   "After analyzing 3 factual claim(s): 1 supported, 2 contradicted, 0 uncertain.
    The majority of claims were contradicted by evidence, indicating this news is likely FAKE."
   ```

---

### 7. RAG: Embedding Model (`rag/embeddings.py`)

Converts text into 384-dimensional dense vector embeddings for semantic search.

| Property | Value |
|---|---|
| Model | `all-MiniLM-L6-v2` |
| Framework | `sentence-transformers` |
| Dimensions | 384 |
| Loading | Once at startup (singleton) |
| Methods | `embed(text)` → single vector, `embed_many(texts)` → batch matrix |

**How it works:**
- Input text is tokenized and passed through a 6-layer MiniLM transformer
- Output is a 384-dimensional float vector where semantically similar texts produce similar vectors
- Used for: FAISS indexing, claim-evidence cosine similarity scoring

---

### 8. RAG: Vector Store (`rag/vector_store.py`)

FAISS-based vector database for fast similarity search.

| Property | Value |
|---|---|
| Index Type | `IndexFlatIP` (Inner Product) |
| Similarity Metric | Cosine similarity (via L2-normalized inner product) |
| Persistence | `index.faiss` (binary) + `documents.json` (metadata) |
| Search Speed | Sub-millisecond for 10K+ documents |

**Operations:**
- **`add_documents(embeddings, documents)`**: L2-normalizes embeddings, adds to FAISS index, extends document list
- **`search(query_embedding, top_k)`**: Normalizes query, runs FAISS inner product search, returns `(document, score)` pairs
- **`save(folder)` / `load(folder)`**: Persists/loads index to/from disk for crash recovery

**Database Build Process:**
1. Reads JSON files from `data/documents/` (3 files: `expanded_facts.json`, `fact_checks.json`, `research_dataset_facts.json`)
2. Extracts `text` or `content` field from each document
3. Encodes all texts to 384-dim embeddings via batch encoding
4. Adds L2-normalized embeddings to FAISS index
5. Saves to `data/vector_db/` (persistent across restarts)

---

### 9. LLM Interface (`utils/llm.py`)

Centralized LLM wrapper supporting two backends with automatic detection.

**Backend Selection:**
```python
# Auto-detect: if GROQ_API_KEY is set → use Groq, otherwise → Ollama
USE_GROQ = bool(os.environ.get("GROQ_API_KEY", ""))
```

| Backend | URL | Model | Use Case |
|---|---|---|---|
| **Groq API** | `https://api.groq.com/openai/v1/chat/completions` | `meta-llama/llama-4-scout-17b-16e-instruct` | Public deployment (free tier) |
| **Ollama** | `http://localhost:11434/api/generate` | `gemma3:4b` | Local development |

**`call_llm(prompt, system, temperature, max_tokens, timeout)`:**
- Routes to `_call_groq()` or `_call_ollama()` based on `USE_GROQ` flag
- Cleans `<think>...</think>` tags from reasoning model outputs
- Raises typed exceptions: `ConnectionError`, `TimeoutError`, `RuntimeError`

**`call_llm_vision(image_b64, prompt, mime_type)`:**
- Groq-only: sends base64 image + text prompt as multimodal input
- Used by the OCR pipeline for Groq Vision extraction
- LLaMA 4 Scout supports multimodal (text + image) input natively

**Error Handling:**
- HTTP 401 → "Invalid API key"
- HTTP 429 → "Rate limit hit"
- Connection errors → descriptive message suggesting Groq API key setup
- Invalid JSON → RuntimeError with context

---

### 10. Text Utilities (`utils/text.py`)

Shared NLP utility functions used across all agents.

**`STOP_WORDS` (set, ~130 words):**
A comprehensive set of English stop words covering articles, prepositions, conjunctions, pronouns, determiners, adverbs, and common verbs. Used by all keyword extraction functions to filter noise.

**`extract_keywords(text)`:**
Returns lowercase words (4+ chars) and numbers (2+ digits), excluding stop words. Used by the verification agent for entity mismatch detection and safety-net checks.

**`extract_content_words(text, min_length=2)`:**
Returns lowercase alphabetic words (3+ chars by default), excluding stop words. Used for keyword overlap scoring in evidence retrieval.

**`check_relevance(claim, evidence_text, min_overlap=2)`:**
Returns `True` if evidence shares ≥ 2 content words with the claim. Used as a relevance gate in RAG and Wikipedia search.

**`cosine_similarity(vec_a, vec_b)`:**
Computes cosine similarity between two numpy vectors. Returns 0.0 if either vector has zero magnitude. Used by evidence agent for scoring Wikipedia and NewsAPI results against claims.

**`keyword_overlap_ratio(text_a, text_b)`:**
Returns `(overlap_set, ratio)` — the set of shared content words and the ratio relative to text_a's word count.

---

### 11. OCR Pipeline

Image-to-text extraction for screenshot uploads. Implements a **5-tier fallback chain** to maximize extraction success across different environments.

```
Screenshot Upload
       │
       ▼
  ┌─────────────────┐
  │ 1. Groq Vision  │  ← Cloud: LLaMA 4 Scout (via call_llm_vision)
  │    (if GROQ_API) │
  └────────┬────────┘
           │ fails
           ▼
  ┌─────────────────┐
  │ 2. Gemini Vision│  ← Cloud: Gemini 2.0 Flash (via REST API)
  │  (if GEMINI_KEY) │
  └────────┬────────┘
           │ fails
           ▼
  ┌─────────────────┐
  │ 3. Ollama VLM   │  ← Local: minicpm-v model
  │   (localhost)    │
  └────────┬────────┘
           │ fails or < 5 chars
           ▼
  ┌─────────────────┐
  │ 4. Surya OCR    │  ← Deep learning document OCR
  │  (best fallback) │
  └────────┬────────┘
           │ fails or < 10 chars
           ▼
  ┌─────────────────┐
  │ 5. EasyOCR      │  ← Last resort (lazy-loaded singleton)
  │   (gpu=False)   │
  └─────────────────┘
```

**Text Cleaning:** All OCR outputs go through `_clean()` which removes:
- Markdown bold/italic markers (`**text**`, `*text*`)
- Header markers (`### text`)
- Label patterns (`**Title:** text`)
- Multiple newlines → single periods

---

## 🔄 Data Flow

### Happy Path: Text Claim Verification

```
Step 1:  User submits claim "Messi won the 2022 World Cup with Portugal"
             │
             ▼
Step 2:  Flask POST /verify → controller.process_news()
             │
             ├── Cache check → MISS
             │
             ▼
Step 3:  Claim Extraction
             │  Short input (< 200 chars) → skip LLM, use as single claim
             │
             ▼
Step 4:  Evidence Retrieval (per claim)
             │
             ├── 4a. FAISS RAG search (synchronous, ~1ms)
             │       → Embed claim → Inner product search → top-5 → filter by score ≥ 0.50
             │
             ├── 4b. Wikipedia + NewsAPI (PARALLEL via ThreadPoolExecutor)
             │       ├── Wikipedia: extract "Messi" + "World Cup" → fetch pages → cosine score
             │       └── NewsAPI: "messi world cup" → fetch articles → cosine score
             │
             └── 4c. Merge + deduplicate + sort by score → top 10 evidence items
             │       → Filter: only items with score ≥ 0.55 used for debate
             │
             ▼
Step 5:  Debate-Lite Verification
             │
             ├── 5a. Single LLM call — Advocate/Skeptic/Judge self-debate
             │       → Parse verdict + reasoning from output
             │
             ├── 5b. If Uncertain → Safety-Net (keyword overlap + entity checks)
             │
             └── 5c. If Supported → Entity mismatch check → Role mismatch check
             │       → "Portugal" ≠ "Argentina" in evidence → OVERRIDE to Contradicted
             │
             ▼
Step 6:  Verdict Aggregation
             │  1 claim, 1 contradicted → FAKE (confidence: 100%)
             │
             ▼
Step 7:  LLM generates explanation with source citations
             │
             ▼
Step 8:  Cache result (LRU, max 20) → Render result.html
             │
             ▼
Step 9:  User sees "FAKE" verdict with evidence and reasoning
```

### OCR Path: Screenshot Upload

```
Step 1:  User uploads screenshot → Flask validates (extension + 10MB size)
Step 2:  OCR chain: Groq Vision → Gemini → Ollama minicpm-v → Surya → EasyOCR
Step 3:  Extracted text → Standard pipeline (Steps 3-9 above)
Step 4:  Uploaded file deleted from server
```

---

## 📡 API Endpoints

### Internal Flask Routes

| Method | Route | Purpose | Input | Output |
|---|---|---|---|---|
| `GET` | `/` | Home page | — | `index.html` (claim input form) |
| `POST` | `/verify` | Verify a claim | `news_text` (string) or `screenshot` (file) | `result.html` (dossier view) |
| `GET` | `/history` | View past results | — | `history.html` (last 50 dossiers) |
| `GET` | `/dossier/<id>` | View specific result | Dossier ID | `result.html` (re-rendered) |

### External API Integrations

**Groq LLM API:**
```http
POST https://api.groq.com/openai/v1/chat/completions
Headers: Authorization: Bearer <GROQ_API_KEY>
Body: { model, messages[], temperature, max_tokens }
```

**Ollama LLM API (local fallback):**
```http
POST http://localhost:11434/api/generate
Body: { model: "gemma3:4b", prompt, system, stream: false, options: { num_predict, temperature } }
```

**Wikipedia OpenSearch API:**
```http
GET https://en.wikipedia.org/w/api.php?action=opensearch&search={term}&limit=3&format=json
```

**NewsAPI:**
```http
GET https://newsapi.org/v2/everything?q={keywords}&apiKey={key}&language=en&sortBy=relevancy&pageSize=5
```

**Gemini Vision API (OCR fallback):**
```http
POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={key}
Body: { contents: [{ parts: [{ text: prompt }, { inline_data: { mime_type, data: base64 } }] }] }
```

---

## 🗄️ Database Design

VERIDEX uses a **Hybrid Vector Database** — no traditional SQL/NoSQL is used.

### FAISS Vector Index

| Property | Value |
|---|---|
| Type | `IndexFlatIP` (Inner Product) |
| Dimension | 384 |
| Normalization | L2-normalized (cosine similarity via IP) |
| File | `data/vector_db/index.faiss` (binary) |

### Document Store

| Property | Value |
|---|---|
| Format | JSON array |
| File | `data/vector_db/documents.json` |
| Schema | `{ text, source, content, category, date }` |

### Source Corpus (3 files in `data/documents/`)

| File | Size | Description |
|---|---|---|
| `expanded_facts.json` | 28.6 KB | Expanded factual evidence corpus |
| `fact_checks.json` | 12.5 KB | Curated fact-check records |
| `research_dataset_facts.json` | 16.3 KB | Research dataset facts |

### In-Memory Structures

| Structure | Type | Purpose | Bound |
|---|---|---|---|
| `controller._cache` | `OrderedDict` | LRU result cache | Max 20 entries |
| `_demo_history` | `list` | UI verification history | Max 50 entries |
| `vector_store.documents` | `list[dict]` | Parallel document metadata | Matches FAISS index |
| `_ocr_reader` | `easyocr.Reader` | Lazy-loaded OCR singleton | 1 instance |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Ollama** (for local development) — install from [ollama.com](https://ollama.com)
- **OR** a free **Groq API key** (for deployment) — get from [console.groq.com](https://console.groq.com)

### Installation

```bash
# 1. Clone the repository
git clone <repository_url>
cd veridex

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your API keys (see Environment Variables section)
```

### Running Locally (with Ollama)

```bash
# 1. Start Ollama and pull required models
ollama serve
ollama pull gemma3:4b          # Main LLM (required)
ollama pull minicpm-v           # Vision model for OCR (optional)

# 2. Start VERIDEX
python app.py

# 3. Open browser
# Navigate to http://localhost:5000
```

### Running with Groq API (Recommended for Deployment)

```bash
# 1. Set Groq API key in .env
GROQ_API_KEY=your_groq_api_key_here

# 2. Start VERIDEX (no Ollama needed)
python app.py
```

---

## 🐳 Docker Deployment

### Using Docker

```bash
# Build
docker build -t veridex .

# Run
docker run -p 5000:5000 --env-file .env veridex
```

### Using Docker Compose

```bash
docker-compose up --build
# Visit: http://localhost:5000
```

**Docker Image Details:**
- Base: `python:3.11-slim`
- Includes: system libraries for EasyOCR (`libgl1-mesa-glx`, `libglib2.0-0`)
- WSGI: Gunicorn with 2 workers, 120s timeout
- Health check: every 30s, 90s startup grace period
- Volumes: `./data` and `./rag` persisted for FAISS index data

---

## ⚙️ Environment Variables

Configure via `.env` file (copy from `.env.example`):

| Variable | Required | Default | Description |
|---|---|---|---|
| `FLASK_SECRET_KEY` | Yes | `veridex-dev-key-...` | Flask session signing key |
| `GROQ_API_KEY` | No* | — | Groq cloud LLM API key ([get free](https://console.groq.com)) |
| `GROQ_MODEL` | No | `meta-llama/llama-4-scout-17b-16e-instruct` | Groq model name |
| `OLLAMA_MODEL` | No | `gemma3:4b` | Ollama model name (local dev) |
| `NEWS_API_KEY` | No | — | NewsAPI key ([get free](https://newsapi.org)) |
| `GEMINI_API_KEY` | No | — | Google Gemini Vision API key (OCR fallback) |

> *Either `GROQ_API_KEY` or a running Ollama instance is required.

---

## ⚡ System Efficacy & Pipeline Evaluation

To rigorously evaluate the VERIDEX multi-agent pipeline's final decision-making capabilities, the system's output is measured against a verified ground-truth dataset. Although the reasoning is handled by autonomous agents rather than a traditional ML classifier, the final task is a **Multi-Class Classification** (REAL, FAKE, UNCERTAIN).

**Pipeline Evaluation Metrics:**
- **Overall Accuracy**: The percentage of claims where the agent voting mechanism arrived at the correct final verdict.
- **Precision & Recall**: Evaluates system reliability. Precision measures how often our "FAKE" verdicts are truly fake, while Recall measures the system's success rate in catching all fake claims in the dataset.
- **F1-Score**: Provides a balanced metric to ensure agents aren't overly biased toward predicting one specific category.
- **Confusion Matrix Analysis**: Visualizes the final decisions to identify edge cases, such as mapping exactly how often agents default to 'UNCERTAIN' on claims that are actually 'FAKE'.

### Runtime Performance

| Metric | Target | Achieved |
|---|---|---|
| Single claim verification | < 15s | ~10–12s |
| Cached query response | < 100ms | ~5ms |
| FAISS search (10K docs) | < 10ms | ~1ms |
| OCR (VLM) | < 10s | ~3–5s |

**Speed Optimizations:**
- Single self-debate call per claim (not 3 separate LLM calls) — **3× faster**
- Short input bypass: skips claim extraction LLM call for < 200 chars
- Claim embedding computed once, reused across all 3 search methods
- Wikipedia + NewsAPI searches run in parallel via `ThreadPoolExecutor`
- Wikipedia search terms reduced to 2 (from 3), rate limit lowered to 0.2s
- EasyOCR reader lazy-loaded (only initialized on first image upload)
- LRU cache eliminates redundant pipeline runs for repeat queries

---

## 🔐 Security

| Measure | Implementation |
|---|---|
| **API Key Protection** | Stored in `.env`, loaded via `python-dotenv`, excluded from VCS via `.gitignore` |
| **Upload Validation** | Extension whitelist (`png/jpg/jpeg/webp/bmp/gif`), 10MB size cap, `secure_filename()` |
| **Temporary Files** | Uploaded images deleted immediately after OCR processing |
| **Memory Bounds** | History capped at 50, cache at 20 — prevents unbounded memory growth |
| **Ollama Security** | Localhost-only (`127.0.0.1:11434`), no external network exposure |
| **Wikipedia Rate Limiting** | 0.2s delay between calls, user-agent header per Wikimedia policy |
| **LLM Output Sanitization** | Think-tag stripping, markdown cleanup, verdict parsing with fallbacks |
| **Input Validation** | Text claims stripped and empty-checked; LLM outputs cleaned before display |

---

## 🔮 Future Improvements

### Short-Term
- User authentication (Flask-Login)
- Redis-backed result cache (multi-process)
- REST API endpoint (`/api/verify`) for programmatic access
- Batch claim verification

### Medium-Term
- Multi-language support (`paraphrase-multilingual-MiniLM-L12-v2`)
- Source credibility scoring database
- Knowledge graph integration (entity-relationship)
- User feedback loop for model improvement

### Long-Term
- Multi-modal verification (video, audio)
- Real-time social media monitoring (Kafka-based)
- Federated learning across institutions
- Explainable AI dashboard with interactive debate visualization

---

## 📚 Further Documentation

- [System Design Document](./SYSTEM_DESIGN.md) — Comprehensive 13-section system design
- [System Architecture](./SYSTEM_MODELING_AND_ARCHITECTURE.md) — Detailed architecture modeling

---

## 📄 License

This project is developed for academic purposes as part of a multi-agent AI research demonstration.

---

*VERIDEX — Agent-Based Fake News Detection Using Multi-Agent AI*
*Version 1.0 | April 2026*
