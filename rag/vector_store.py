"""
vector_store.py - FAISS Vector Database

WEEK 4: RAG Implementation
Student 3 - Evidence Retrieval Agent

What this does:
- Stores document embeddings
- Enables fast similarity search
- Returns most relevant documents for a query
"""

import faiss
import numpy as np
import json
import os


class VectorStore:
    """
    FAISS-based Vector Database.
    
    FAISS = Facebook AI Similarity Search
    - Stores vectors (embeddings)
    - Finds similar vectors very fast
    - Works with millions of documents
    """
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product = cosine similarity
        self.documents = []
        self.is_built = False
    
    def add_documents(self, embeddings: np.ndarray, documents: list):
        """
        Add documents to the database.
        
        Args:
            embeddings: numpy array of shape (n_docs, 384)
            documents: list of document dictionaries
        """
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings.astype(np.float32))
        self.documents.extend(documents)
        self.is_built = True
        
        print(f"[RAG] Added {len(documents)} documents. Total: {len(self.documents)}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list:
        """
        Search for similar documents.
        
        Args:
            query_embedding: the query vector
            top_k: number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        if not self.is_built:
            return []
        
        # Normalize query
        query = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)
        
        # Search
        scores, indices = self.index.search(query, min(top_k, len(self.documents)))
        
        # Return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents) and idx >= 0:
                results.append({
                    "document": self.documents[idx],
                    "score": float(score)  # Higher = more similar
                })
        
        return results
    
    def save(self, folder: str):
        """Save database to disk."""
        os.makedirs(folder, exist_ok=True)
        faiss.write_index(self.index, os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "documents.json"), "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
        print(f"[RAG] Saved to {folder}")
    
    def load(self, folder: str) -> bool:
        """Load database from disk."""
        index_path = os.path.join(folder, "index.faiss")
        docs_path = os.path.join(folder, "documents.json")
        
        if os.path.exists(index_path) and os.path.exists(docs_path):
            self.index = faiss.read_index(index_path)
            with open(docs_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)
            self.is_built = True
            print(f"[RAG] Loaded {len(self.documents)} documents")
            return True
        return False


# Quick test
if __name__ == "__main__":
    from embeddings import EmbeddingModel
    
    print("\n" + "="*50)
    print("VECTOR STORE TEST")
    print("="*50)
    
    model = EmbeddingModel()
    store = VectorStore()
    
    # Add sample documents
    docs = [
        {"id": 1, "text": "Tesla was founded by Martin Eberhard and Marc Tarpenning in 2003"},
        {"id": 2, "text": "Elon Musk joined Tesla in 2004 as chairman"},
        {"id": 3, "text": "The Eiffel Tower is located in Paris, France"},
    ]
    
    texts = [d["text"] for d in docs]
    embeddings = model.embed_many(texts)
    store.add_documents(embeddings, docs)
    
    # Search
    query = "Who founded Tesla?"
    query_vec = model.embed(query)
    results = store.search(query_vec, top_k=2)
    
    print(f"\nQuery: '{query}'")
    for r in results:
        print(f"  Score {r['score']:.2f}: {r['document']['text']}")
