# VERIDEX Architecture Impact & System Modeling Report

This document serves as the official system modeling summary and architectural impact analysis for the VERIDEX Fact-Checking Platform following the transition from local models to cloud-based LLM APIs.

---

## 1. System Modeling & Diagrams

The following system models have been generated using strict professional standards (perfect orthogonal routing, no line intersections) and are available in the `/docs` directory as exportable SVG files:

### 1.1 Use Case Diagram (`usecase_diagram.svg`)
**Purpose:** Illustrates the interactions between external actors and the system's core functionalities.
- **Actors:** End User, Administrator, and External APIs (Groq, Wikipedia, NewsAPI).
- **Explanation:** Demonstrates how primary operations (raw text submission vs image upload) both filter through the OCR fallback chain and funnel directly into the core `Extract Claims (LLM)` module via `«include»` relationships.

### 1.2 Class Diagram (`class_diagram.svg`)
**Purpose:** Details the static structure, object-oriented design, modules, and relationships.
- **Components:** Outlines the exact relationships between the `FlaskApp`, the `PipelineController`, and the four core agent modules (`ClaimAgent`, `EvidenceAgent`, `VerificationAgent`, `DecisionAgent`).
- **Explanation:** Shows composition relationships where the Pipeline Controller instantiates the agents, and dependency lines where all agents cleanly rely on the shared `utils/llm.py` infrastructure.

### 1.3 Sequence Diagram (`sequence_diagram.svg`)
**Purpose:** Maps the chronological, step-by-step execution flow of the fact-checking process.
- **Components:** Represents lifelines for User, FlaskApp, Controller, and all Agents.
- **Explanation:** Highlights the `alt` fragment for identifying text vs image processing, followed by the parallel external loop iterating over each extracted claim, executing retrieval, debate, and majority voting logic asynchronously.

### 1.4 Activity Diagram (`activity_diagram.svg`)
**Purpose:** Models the dynamic control and component flow from start to completion.
- **Components:** Decision nodes, parallel execution forks, and join nodes.
- **Explanation:** Specifically highlights the `Parallel Retrieval` fork where FAISS, Wikipedia, and NewsAPI are queried simultaneously via `ThreadPoolExecutor`, merging cleanly before entering the Dispute Verification phase. Also displays the early-exit `UNCERTAIN` path if no claims are extracted.

### 1.5 Data Flow Diagram (Level 1) (`dataflow_diagram.svg`)
**Purpose:** Focuses purely on how data stores, processes, and external entities transform input data.
- **Components:** Flow arrays mapping raw inputs, cleaned text, query arrays, AI responses, and Final Verdict HTML.
- **Explanation:** Provides a clear mapping of precisely *when* and *where* data interacts with the two internal data stores (`LRU Cache` and `FAISS Base`).

---

## 2. Impact of Architecture Changes

The transition to a cloud-first (Groq API) architecture, accompanied by the implementation of a rigorous RAG pipeline and debate-lite validation mechanism, has fundamental impacts on the development lifecycle.

### 2.1 System Requirements
*   **Infrastructure Reduction:** Local GPU (CUDA) and significant RAM requirements have been entirely eliminated. The application is now extremely lightweight and can be deployed on standard VPS or serverless architectures (Render, Railway).
*   **API Dependency:** The system now strictly requires high-uptime external connections and verified API Keys (`GROQ_API_KEY`, `NEWS_API_KEY`, `GEMINI_API_KEY`).
*   **Latency Profile:** While initial token generation is significantly faster via Groq (up to 800 tokens/sec), the overall latency is now entirely network-bound rather than compute-bound.

### 2.2 System Design
*   **Decoupled Intelligence:** By abstracting all model interactions to `utils/llm.py`, the system is model-agnostic. We can swap LLaMA 4 Scout for a future GPT, Claude, or local model purely by modifying a single utility file.
*   **Stateless Scaling:** The `PipelineController` now utilizes an OrderedDict LRU cache that limits memory footprint. Because the architecture is state-agnostic (no session persistence required mid-check), it can be horizontally scaled under an orchestrator like Kubernetes.

### 2.3 Development Methodology
*   **Cloud-First Testing:** Developers can no longer successfully build or test the core pipeline offline.
*   **Mock-Driven Development:** Feature development must heavily rely on mocking the `call_llm` interfaces and external APIs so engineers don't burn through paid API quotas or get rate-limited during active development loops.

---

## 3. Testing Considerations & Updated Approach

Because the system incorporates stochastic LLM engines evaluating truthfulness, deterministic testing must be carefully adapted. 

### 3.1 Types of Testing Impacted

#### A. Unit Testing
*   **Impact:** Massive shift toward Mocking techniques.
*   **Approach:** Standard `unittest.mock.patch` must be used aggressively. Unit tests now evaluate *whether the programmatic logic works correctly when an LLM returns format X*, rather than evaluating the LLM accuracy itself.
*   **Focus Areas:** Entity mismatch detection (`_detect_entity_mismatch`), regex stripping (`clean_think_tags`), JSON parsing guards, and cache hit/miss behavior.

#### B. Integration Testing
*   **Impact:** Must validate third-party connection stability and latency.
*   **Approach:** Implementing dedicated tests for the OCR fallback chain logic (ensuring Groq Vision falling back to Gemini works as expected natively) and verifying the FAISS + NewsAPI endpoints are hydrating the `EvidenceAgent` successfully.

#### C. System (End-to-End) Testing
*   **Impact:** E2E tests are now highly subject to LLM hallucination or variation.
*   **Approach:** Implement "Golden Test Cases" — 100 benchmark assertions (50 True, 50 False). The system test should run these through the *live* LLMs to track the aggregate Accuracy/F1 Score of the *agents*, rather than demanding character-by-character string matching.

#### D. Regression Testing
*   **Impact:** Updating the underlying model (e.g., from LLaMA 3 to LLaMA 4) can silently break extraction formatting or shift verdict thresholds.
*   **Approach:** Regression suites must now include deterministic benchmark logs. Every pull request involving `utils/llm.py` must run against the Golden Test Cases to ensure regression into "Supported" hallucinations has not returned.

### 3.2 Key Testing Focus: Safety Net Override
The `_safety_net()` algorithmic override inside the `VerificationAgent` is the most critical programmatic component. Test cases must exhaustively prove that:
1.  **True Positive Rejection:** If the LLM generates a "Supported" verdict but the programmatic safety net detects conflicting entities between the query and the evidence, the system *must* override to "Refuted".
2.  **Uncertainty Handling:** If data retrieval fails entirely (API timeout), the system must cleanly default to "Uncertain" without hard-crashing the Flask route.
