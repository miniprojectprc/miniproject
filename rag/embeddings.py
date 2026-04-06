"""
embeddings.py - Convert text to numerical vectors

WEEK 4: RAG Implementation
Student 3 - Evidence Retrieval Agent

What this does:
- Takes text (like a sentence)
- Converts it to numbers (384 numbers)
- Similar texts = similar numbers
"""

from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    """
    Converts text to embeddings using Sentence Transformers.
    
    Model: all-MiniLM-L6-v2
    - Fast and lightweight
    - Creates 384-dimensional vectors
    - Good for semantic search
    """
    
    def __init__(self):
        print("[RAG] Loading embedding model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384
        print("[RAG] Embedding model ready!")
    
    def embed(self, text: str) -> np.ndarray:
        """Convert single text to vector."""
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_many(self, texts: list) -> np.ndarray:
        """Convert multiple texts to vectors."""
        return self.model.encode(texts, convert_to_numpy=True)


# Quick test
if __name__ == "__main__":
    model = EmbeddingModel()
    
    text1 = "Tesla was founded by Elon Musk"
    text2 = "Elon Musk started Tesla company"
    text3 = "The weather is nice today"
    
    vec1 = model.embed(text1)
    vec2 = model.embed(text2)
    vec3 = model.embed(text3)
    
    # Similar texts should have higher similarity
    sim_1_2 = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    sim_1_3 = np.dot(vec1, vec3) / (np.linalg.norm(vec1) * np.linalg.norm(vec3))
    
    print(f"\n'{text1}' vs '{text2}'")
    print(f"Similarity: {sim_1_2:.2f} (should be HIGH)")
    
    print(f"\n'{text1}' vs '{text3}'")
    print(f"Similarity: {sim_1_3:.2f} (should be LOW)")
