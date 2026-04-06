"""
evidence_agent.py - Evidence Retrieval Agent (RAG + APIs)

Step 4.4: Evidence Retrieval Agent
    - Input: Claim (string)
    - Output: Top relevant documents (list)
    - Searches FAISS vector database using cosine similarity

Step 5.1: API Integration
    - Wikipedia API (for factual evidence)
    - NewsAPI (for current news)

Step 5.2: Combine RAG + API Results
    - Vector DB documents + API results merged
    - RAG results prioritized, APIs used as fallback

Performance improvements:
    - Claim embeddings hoisted above loops (Issue 5A)
    - Wiki + NewsAPI run in parallel (Issue 13B)
    - Wikipedia search terms reduced to 2, rate limit lowered (Issue 16A)
    - Cosine similarity via shared utility (Issue 2A)
"""

import os
import sys
import re
import time
import requests
import numpy as np
import wikipediaapi
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

# Load .env file for API keys
load_dotenv()

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
from utils.text import (
    STOP_WORDS,
    check_relevance,
    extract_content_words,
    cosine_similarity,
)


class EvidenceAgent:
    """
    Evidence Retrieval Agent using RAG + APIs.

    Retrieves relevant documents for a given claim from:
    1. FAISS Vector Database (local, fast, primary source)
    2. Wikipedia API (factual backup)
    3. NewsAPI (current news backup)

    Uses cosine similarity for relevance scoring.
    """

    # --- Similarity Thresholds ---
    THRESHOLD_HIGH = 0.6
    THRESHOLD_MEDIUM = 0.45
    THRESHOLD_LOW = 0.50

    # --- Wikipedia API Settings ---
    WIKI_USER_AGENT = "FakeNewsDetectionAgent/1.0 (Student Project; Python)"
    WIKI_MAX_SUMMARY_LENGTH = 500
    WIKI_CONFIDENCE_PENALTY = 0.08
    WIKI_MIN_RELEVANCE_WORDS = 2
    WIKI_RATE_LIMIT_DELAY = 0.2  # Issue 16A: reduced from 0.5
    WIKI_KEYWORD_BOOST = 0.08

    # --- NewsAPI Settings ---
    NEWS_API_BASE_URL = "https://newsapi.org/v2/everything"
    NEWS_API_CONFIDENCE_PENALTY = 0.10
    NEWS_API_MAX_ARTICLES = 5
    NEWS_API_KEYWORD_BOOST = 0.06

    def __init__(self, docs_folder: str = "data/documents", db_folder: str = "data/vector_db"):
        """
        Initialize the Evidence Agent.

        Sets up:
        - Embedding model (sentence-transformers, 384-dim vectors)
        - FAISS vector database
        - Wikipedia API client
        """
        print("\n" + "=" * 50)
        print("INITIALIZING EVIDENCE AGENT")
        print("=" * 50)

        self.docs_folder = docs_folder
        self.db_folder = db_folder

        # Step 4.3: Embedding model for cosine similarity
        print("\n[Step 1] Loading embedding model...")
        self.embedding_model = EmbeddingModel()

        # Step 4.3: FAISS vector database
        print("\n[Step 2] Setting up vector database...")
        self.vector_store = VectorStore(dimension=384)

        # Step 5.1: Wikipedia API
        print("\n[Step 3] Initializing Wikipedia API...")
        self.wiki = wikipediaapi.Wikipedia(
            user_agent=self.WIKI_USER_AGENT,
            language='en',
            extract_format=wikipediaapi.ExtractFormat.WIKI
        )
        self._wiki_last_call = 0
        print("[Step 3] Wikipedia API ready!")

        # Load or build the vector database
        if not self._try_load_database():
            print("[Step 2] Building database from documents...")
            self._build_database()

        print("\n" + "=" * 50)
        print("EVIDENCE AGENT READY")
        print(f"Documents in database: {len(self.vector_store.documents)}")
        print("=" * 50 + "\n")

    # ==================== DATABASE MANAGEMENT ====================

    def _try_load_database(self) -> bool:
        """Try to load existing FAISS database from disk."""
        try:
            return self.vector_store.load(self.db_folder)
        except Exception:
            return False

    def _build_database(self):
        """
        Step 4.2 + 4.3: Load documents and build FAISS vector database.

        Reads JSON files from data/documents/, creates embeddings,
        and stores them in the FAISS index for similarity search.
        """
        import json

        documents = []
        if os.path.exists(self.docs_folder):
            for filename in os.listdir(self.docs_folder):
                if filename.endswith(".json"):
                    filepath = os.path.join(self.docs_folder, filename)
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            documents.extend(data)
                        else:
                            documents.append(data)

        if not documents:
            print("[WARNING] No documents found in", self.docs_folder)
            return

        print(f"[Step 2] Found {len(documents)} documents")
        texts = [doc.get("text", doc.get("content", "")) for doc in documents]
        print("[Step 2] Creating embeddings...")
        embeddings = self.embedding_model.embed_many(texts)
        self.vector_store.add_documents(embeddings, documents)
        self.vector_store.save(self.db_folder)

    # ==================== STEP 4.4: RAG SEARCH ====================

    def _search_rag(self, claim: str, claim_embedding: np.ndarray = None, top_k: int = 5) -> List[Dict]:
        """
        Step 4.4: Search FAISS vector database for relevant evidence.

        Uses cosine similarity (via normalized inner product) to find
        the top-k most similar documents to the claim.
        """
        # Use pre-computed embedding if provided, otherwise compute
        embedding = claim_embedding if claim_embedding is not None else self.embedding_model.embed(claim)

        # Cosine similarity search via FAISS (top-k)
        results = self.vector_store.search(embedding, top_k=top_k)

        evidence_list = []
        for r in results:
            doc, score = r["document"], r["score"]

            # Filter out low-relevance results
            if score < self.THRESHOLD_LOW:
                continue

            text = doc.get("text", doc.get("content", ""))
            source = doc.get("source", "Database")

            # Check keyword relevance
            is_relevant = check_relevance(claim, text)
            if not is_relevant and score < self.THRESHOLD_HIGH:
                continue

            evidence_list.append({
                "text": text,
                "source": source,
                "score": round(float(score), 3),
                "evidence_source": "RAG"
            })

        # Sort by score (highest similarity first)
        evidence_list.sort(key=lambda x: x["score"], reverse=True)
        return evidence_list

    # ==================== STEP 5.1: WIKIPEDIA API ====================

    def _search_wikipedia(self, claim: str, claim_embedding: np.ndarray = None) -> List[Dict]:
        """
        Step 5.1: Search Wikipedia API for factual evidence.

        Handles constraints: disambiguation, rate limiting, relevance,
        confidence penalties, and graceful error handling.
        """
        evidence_list = []

        # Rate limiting — prevent too many API calls
        elapsed = time.time() - self._wiki_last_call
        if elapsed < self.WIKI_RATE_LIMIT_DELAY:
            time.sleep(self.WIKI_RATE_LIMIT_DELAY - elapsed)

        try:
            # Extract smart search terms from the claim
            search_terms = self._extract_wiki_search_terms(claim)
            print(f"      [WIKI] Search terms: {search_terms[:2]}")

            # Use pre-computed embedding if provided
            if claim_embedding is None:
                claim_embedding = self.embedding_model.embed(claim)

            # Issue 16A: Reduced from 3 to 2 search terms
            for search_term in search_terms[:2]:
                self._wiki_last_call = time.time()

                # Fetch Wikipedia page
                page = self.wiki.page(search_term)

                if not page.exists():
                    # Fallback: try Wikipedia search API
                    try:
                        search_url = (
                            f"https://en.wikipedia.org/w/api.php?"
                            f"action=opensearch&search={search_term}&limit=3&format=json"
                        )
                        search_resp = requests.get(search_url, timeout=5)
                        if search_resp.status_code == 200:
                            search_data = search_resp.json()
                            if len(search_data) > 1 and search_data[1]:
                                for suggested_title in search_data[1][:2]:
                                    page = self.wiki.page(suggested_title)
                                    if page.exists():
                                        break
                    except Exception:
                        pass

                    if not page.exists():
                        continue

                # Only use summary, not full article
                summary = page.summary
                if len(summary) > self.WIKI_MAX_SUMMARY_LENGTH:
                    summary = summary[:self.WIKI_MAX_SUMMARY_LENGTH] + "..."

                if not summary or len(summary) < 50:
                    continue

                # Check relevance — keyword overlap
                is_relevant = check_relevance(claim, summary)
                if not is_relevant:
                    continue

                # Skip disambiguation pages
                if "may refer to" in summary.lower() or "can refer to" in summary.lower():
                    continue

                # Issue 5A: Use pre-computed claim_embedding + cosine helper
                wiki_embedding = self.embedding_model.embed(summary)
                score = cosine_similarity(claim_embedding, wiki_embedding)

                # Apply confidence penalty for Wikipedia
                adj_score = max(0, score - self.WIKI_CONFIDENCE_PENALTY)

                # Keyword overlap boost
                claim_kw = extract_content_words(claim)
                wiki_kw = extract_content_words(summary)
                kw_overlap = claim_kw & wiki_kw
                kw_ratio = len(kw_overlap) / max(len(claim_kw), 1)
                if kw_ratio >= 0.5:
                    adj_score = min(1.0, adj_score + self.WIKI_KEYWORD_BOOST)

                evidence_list.append({
                    "text": summary,
                    "source": f"Wikipedia: {page.title}",
                    "score": round(adj_score, 3),
                    "evidence_source": "Wikipedia API"
                })

                # Found good evidence — don't need more pages
                if adj_score >= self.THRESHOLD_MEDIUM:
                    break

        except Exception as e:
            # Graceful failure — never crash on API errors
            print(f"      [WIKI API] Error: {str(e)[:60]}")

        evidence_list.sort(key=lambda x: x["score"], reverse=True)
        return evidence_list

    # ==================== STEP 5.1: NEWSAPI ====================

    def _search_newsapi(self, claim: str, claim_embedding: np.ndarray = None) -> List[Dict]:
        """
        Step 5.1: Search NewsAPI for current news articles as evidence.

        Uses the NewsAPI to find real-time news matching the claim.
        Requires NEWS_API_KEY in .env file.
        """
        evidence_list = []

        # Get API key from environment
        api_key = os.getenv("NEWS_API_KEY")
        if not api_key or api_key == "paste_your_key_here":
            print("      [NEWS API] No API key found. Skipping. (Add to .env file)")
            return []

        try:
            # Extract search keywords from claim
            # First: clean any markdown/formatting artifacts from VLM OCR
            clean_claim = re.sub(r'\*\*[A-Za-z ]+:\*\*\s*', '', claim)  # **Title:** etc
            clean_claim = re.sub(r'\*\*|\*|#{1,3}\s*', '', clean_claim)  # bold/headers
            clean_claim = clean_claim.strip()
            if not clean_claim:
                clean_claim = claim

            # Use first sentence for focus
            first_sentence = clean_claim.split('.')[0] if '.' in clean_claim else clean_claim

            # Common verbs/fillers/formatting to skip (beyond STOP_WORDS)
            skip_words = STOP_WORDS | {
                'new', 'says', 'said', 'found', 'reveals', 'shows', 'report',
                'analysis', 'study', 'according', 'sources', 'breaking', 'just',
                'news', 'today', 'recently', 'updated', 'read', 'image', 'video',
                'believe', 'believed', 'speculation', 'may', 'could', 'might',
                'also', 'been', 'have', 'has', 'was', 'were', 'are', 'had',
                'there', 'their', 'made', 'make', 'link', 'links', 'linked',
                'title', 'subtitle', 'body', 'text', 'caption', 'headline',
            }

            # Extract ALL meaningful words (case-insensitive)
            all_words = re.findall(r'[A-Za-z]{3,}', clean_claim)
            meaningful = []
            for w in all_words:
                w_lower = w.lower()
                if w_lower not in skip_words and w_lower not in meaningful:
                    meaningful.append(w_lower)

            # Prioritize: named entities tend to be short-medium words
            # that aren't common English. Score by "uniqueness":
            # DNA, Shroud, Turin, Indian > burial, cloth, origins
            entity_words = []  # likely names/places
            topic_words = []   # likely topics

            for w in meaningful:
                if len(w) <= 6 and w[0].upper() + w[1:] == w.capitalize():
                    # Short, likely a name: Turin, India, Jesus, DNA, Messi
                    entity_words.append(w)
                else:
                    topic_words.append(w)

            # Build query: max 3 keywords for broad results
            # Too many words = 0 results on NewsAPI
            keywords = entity_words[:2] + topic_words[:1]
            if not keywords:
                keywords = meaningful[:3]
            search_query = " ".join(keywords[:3])

            if not search_query:
                return []

            # Call NewsAPI
            params = {
                'q': search_query,
                'apiKey': api_key,
                'language': 'en',
                'sortBy': 'relevancy',
                'pageSize': self.NEWS_API_MAX_ARTICLES
            }

            response = requests.get(self.NEWS_API_BASE_URL, params=params, timeout=10)

            # Handle API errors gracefully
            if response.status_code == 401:
                print("      [NEWS API] Invalid API key. Check .env file.")
                return []
            if response.status_code == 429:
                print("      [NEWS API] Rate limit exceeded. Try again later.")
                return []
            if response.status_code != 200:
                print(f"      [NEWS API] Error: HTTP {response.status_code}")
                return []

            data = response.json()
            articles = data.get('articles', [])

            print(f"      [NEWS API] Query: '{search_query}' → {len(articles)} articles found")

            if not articles:
                print(f"      [NEWS API] No articles returned for query")
                return []

            # Use pre-computed embedding if provided
            if claim_embedding is None:
                claim_embedding = self.embedding_model.embed(claim)

            for article in articles:
                title = article.get('title', '') or ''
                description = article.get('description', '') or ''
                content = article.get('content', '') or ''
                source_name = article.get('source', {}).get('name', 'Unknown')
                published = article.get('publishedAt', '')[:10]
                url = article.get('url', '')

                # Combine title + description + content snippet as evidence text
                article_text = f"{title}. {description}".strip()
                if content and len(content) > len(description):
                    article_text = f"{title}. {content}".strip()

                # Remove "[+XXXX chars]" truncation markers from NewsAPI
                article_text = re.sub(r'\[\+\d+ chars\]', '', article_text).strip()

                if len(article_text) < 30:
                    continue

                # Stricter relevance check — use shared utility
                claim_words = extract_content_words(claim)
                article_words = extract_content_words(article_text)
                overlap = claim_words & article_words
                if len(overlap) < 2:
                    continue

                # Issue 5A: Use pre-computed claim_embedding + cosine helper
                news_embedding = self.embedding_model.embed(article_text)
                score = cosine_similarity(claim_embedding, news_embedding)

                # Skip articles with very low semantic similarity
                if score < 0.20:
                    continue

                # Reduced confidence penalty
                adj_score = max(0, score - 0.05)

                # Keyword overlap boost
                kw_ratio = len(overlap) / max(len(claim_words), 1)
                if kw_ratio >= 0.3:
                    adj_score = min(1.0, adj_score + self.NEWS_API_KEYWORD_BOOST)

                # Add source info to evidence text
                source_info = f" [Source: {source_name}"
                if published:
                    source_info += f", Published: {published}"
                source_info += "]"

                evidence_list.append({
                    "text": article_text + source_info,
                    "source": f"NewsAPI: {source_name} ({published})",
                    "score": round(adj_score, 3),
                    "evidence_source": "NewsAPI"
                })

        except requests.exceptions.Timeout:
            print("      [NEWS API] Request timed out.")
        except requests.exceptions.ConnectionError:
            print("      [NEWS API] No internet connection.")
        except Exception as e:
            print(f"      [NEWS API] Error: {str(e)[:100]}")

        evidence_list.sort(key=lambda x: x["score"], reverse=True)
        return evidence_list

    def _search_duckduckgo(self, claim: str, claim_embedding: np.ndarray = None) -> List[Dict]:
        """
        Fallback Web Search using DuckDuckGo via ddgs (no API key required).
        Excellent for regional news or specific current events that NewsAPI misses.
        """
        evidence_list = []
        try:
            from ddgs import DDGS
        except ImportError:
            print("      [DUCKDUCKGO] 'ddgs' package not installed. Skipping.")
            return []
            
        try:
            # Use raw claim for best DDG results, but try to shorten it a bit if it's too long
            search_query = claim[:70] if len(claim) > 70 else claim
            
            with DDGS() as ddgs:
                results = list(ddgs.text(search_query, max_results=3))
                
            if not results:
                print(f"      [DUCKDUCKGO] No results found for '{search_query}'")
                return []
                
            print(f"      [DUCKDUCKGO] Query: '{search_query}' → {len(results)} results found")
            
            if claim_embedding is None:
                claim_embedding = self.embedding_model.embed(claim)
                
            for r in results:
                title = r.get('title', '')
                body = r.get('body', '')
                url = r.get('href', 'Unknown URL')
                
                article_text = f"{title}. {body}".strip()
                if len(article_text) < 20: continue
                
                # Semantic check
                ddg_embedding = self.embedding_model.embed(article_text)
                score = cosine_similarity(claim_embedding, ddg_embedding)
                
                # Since DDG is direct searching the claim, it's highly relevant. Lower threshold to 0.15
                if score < 0.15:
                    continue
                    
                evidence_list.append({
                    "text": article_text + f" [Source: DuckDuckGo Web Search, {url[:30]}...]",
                    "source": f"DuckDuckGo",
                    "score": round(score, 3),
                    "evidence_source": "DuckDuckGo"
                })
        except Exception as e:
            print(f"      [DUCKDUCKGO] Error: {str(e)[:80]}")
            
        evidence_list.sort(key=lambda x: x["score"], reverse=True)
        return evidence_list

    # ==================== HELPER METHODS ====================

    def _extract_wiki_search_terms(self, claim: str) -> List[str]:
        """
        Extract smart search terms from a claim for Wikipedia.

        Priority:
        1. Proper noun groups ("Albert Einstein") — matches Wikipedia titles
        2. Topic phrases ("Turing test") — multi-word concepts
        3. Key content words — fallback for claims without proper nouns
        """
        # Connectors in proper nouns (van, de, von, etc.)
        name_connectors = {'van', 'von', 'de', 'del', 'la', 'le', 'di', 'da', 'el'}

        # Group consecutive capitalized words as proper noun phrases
        proper_noun_groups = []
        current_group = []

        for word in claim.split():
            clean_word = re.sub(r'[^a-zA-Z]', '', word)
            if not clean_word:
                if current_group:
                    proper_noun_groups.append(" ".join(current_group))
                    current_group = []
                continue

            is_proper = clean_word[0].isupper() and clean_word.lower() not in STOP_WORDS
            is_connector = clean_word.lower() in name_connectors and len(current_group) > 0

            if is_proper or is_connector:
                current_group.append(clean_word)
            else:
                if current_group:
                    proper_noun_groups.append(" ".join(current_group))
                    current_group = []

        if current_group:
            proper_noun_groups.append(" ".join(current_group))

        # Build search terms in priority order
        search_terms = []

        # Priority 1: Proper noun groups
        for group in proper_noun_groups:
            if group and len(group) > 2:
                search_terms.append(group)

        # Priority 2: Topic phrases (consecutive non-stop-words)
        topic_phrases = []
        current_phrase = []
        for word in claim.split():
            clean_word = re.sub(r'[^a-zA-Z]', '', word)
            if clean_word and clean_word.lower() not in STOP_WORDS and len(clean_word) > 2:
                current_phrase.append(clean_word)
            else:
                if len(current_phrase) >= 2:
                    phrase = " ".join(current_phrase)
                    if phrase not in search_terms:
                        topic_phrases.append(phrase)
                current_phrase = []
        if len(current_phrase) >= 2:
            phrase = " ".join(current_phrase)
            if phrase not in search_terms:
                topic_phrases.append(phrase)

        for phrase in topic_phrases:
            capitalized = phrase[0].upper() + phrase[1:] if phrase else phrase
            search_terms.append(capitalized)

        # Priority 3: Key content words (fallback)
        key_words = [
            w for w in claim.split()
            if w.lower() not in STOP_WORDS and len(w) > 2
        ]
        if key_words and not proper_noun_groups and not topic_phrases:
            topic = " ".join(key_words[:4])
            search_terms.append(topic.capitalize())

        # Final fallback
        if not search_terms:
            cleaned = " ".join(
                w for w in claim.split() if w.lower() not in STOP_WORDS
            )
            search_terms.append(cleaned[:50])

        return search_terms

    # ==================== STEP 5.2: COMBINED RETRIEVAL ====================

    def retrieve_evidence(self, claim: str) -> List[Dict]:
        """
        Step 5.2: Retrieve evidence by combining RAG + API results.

        Pipeline:
        1. Search FAISS vector database (local, synchronous — fast)
        2. Search Wikipedia + NewsAPI in parallel (Issue 13B)
        3. Merge all results, deduplicate, sort by score
        """
        if not claim or not isinstance(claim, str):
            return []

        print(f"\n  [Evidence Agent] Searching for: '{claim[:50]}...'")

        # Performance: compute claim embedding ONCE, reuse across all 3 search methods
        claim_embedding = self.embedding_model.embed(claim)

        all_evidence = []
        sources_checked = []

        # Step 4.4: Search RAG (local knowledge base) — keep synchronous (fast)
        try:
            rag_evidence = self._search_rag(claim, claim_embedding=claim_embedding)
            if rag_evidence:
                print(f"      [RAG] Found {len(rag_evidence)} relevant documents")
                all_evidence.extend(rag_evidence)
            else:
                print(f"      [RAG] No local evidence found")
            sources_checked.append("RAG")
        except Exception as e:
            print(f"      [RAG] Error: {str(e)[:80]}")
            sources_checked.append("RAG(failed)")

        # Issue 13B: Search Wikipedia + NewsAPI + DDG in PARALLEL (Network I/O)
        wiki_evidence = []
        news_evidence = []
        ddg_evidence = []

        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                print(f"      [PARALLEL] Starting Wiki + NewsAPI + DuckDuckGo searches...")
                wiki_future = executor.submit(self._search_wikipedia, claim, claim_embedding)
                news_future = executor.submit(self._search_newsapi, claim, claim_embedding)
                ddg_future = executor.submit(self._search_duckduckgo, claim, claim_embedding)

                # Collect Wikipedia results
                try:
                    wiki_evidence = wiki_future.result(timeout=15)
                    if wiki_evidence: print(f"      [WIKI] Found {len(wiki_evidence)} Wikipedia results")
                    sources_checked.append("Wikipedia")
                except Exception as e:
                    print(f"      [WIKI] Error: {str(e)[:80]}")
                    sources_checked.append("Wikipedia(failed)")

                # Collect NewsAPI results
                try:
                    news_evidence = news_future.result(timeout=15)
                    if news_evidence: print(f"      [NEWS] Found {len(news_evidence)} news articles")
                    sources_checked.append("NewsAPI")
                except Exception as e:
                    print(f"      [NEWS] Error: {str(e)[:80]}")
                    sources_checked.append("NewsAPI(failed)")
                    
                # Collect DuckDuckGo results
                try:
                    ddg_evidence = ddg_future.result(timeout=15)
                    if ddg_evidence: print(f"      [DDG] Found {len(ddg_evidence)} web results")
                    sources_checked.append("DuckDuckGo")
                except Exception as e:
                    print(f"      [DDG] Error: {str(e)[:80]}")
                    sources_checked.append("DuckDuckGo(failed)")

        except Exception as e:
            print(f"      [PARALLEL] ThreadPool error: {str(e)[:80]}")
            # Fallback: try sequentially if threading fails
            try:
                wiki_evidence = self._search_wikipedia(claim, claim_embedding)
                sources_checked.append("Wikipedia(fallback)")
            except Exception:
                sources_checked.append("Wikipedia(failed)")
            try:
                news_evidence = self._search_newsapi(claim, claim_embedding)
                sources_checked.append("NewsAPI(fallback)")
            except Exception:
                sources_checked.append("NewsAPI(failed)")
            try:
                ddg_evidence = self._search_duckduckgo(claim, claim_embedding)
                sources_checked.append("DDG(fallback)")
            except Exception:
                sources_checked.append("DDG(failed)")

        all_evidence.extend(wiki_evidence)
        all_evidence.extend(news_evidence)
        all_evidence.extend(ddg_evidence)

        print(f"      [SOURCES] Checked: {', '.join(sources_checked)}")

        if not all_evidence:
            print(f"      [!] No evidence found from any source")
            return []

        # Deduplicate by checking text similarity
        unique_evidence = []
        seen_texts = set()
        for e in all_evidence:
            text_key = e.get("text", "")[:100].lower().strip()
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                unique_evidence.append(e)

        # Sort by score (highest first) and return top results
        unique_evidence.sort(key=lambda x: x["score"], reverse=True)
        print(f"      [TOTAL] {len(unique_evidence)} unique evidence items from {len(set(e['evidence_source'] for e in unique_evidence))} sources")
        return unique_evidence[:10]


# ==================== TEST ====================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("EVIDENCE AGENT TEST")
    print("=" * 60)

    agent = EvidenceAgent()

    test_claims = [
        "Albert Einstein was born in Germany",
        "The Earth is flat",
        "Python programming language was created by Guido van Rossum",
        "Elon Musk founded Tesla",
        "India got independence in 1947",
    ]

    for claim in test_claims:
        evidence = agent.retrieve_evidence(claim)
        print(f"\n  Claim: '{claim}'")
        if evidence:
            for e in evidence[:2]:
                print(f"    Score: {e['score']:.3f} | Source: {e['source'][:30]}")
                print(f"    Text: {e['text'][:80]}...")
        else:
            print(f"    No evidence found")
