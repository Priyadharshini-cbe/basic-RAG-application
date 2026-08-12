import os
from typing import List
from sentence_transformers import SentenceTransformer

class LocalEmbeddingManager:
    """
    Local embedding generator using sentence-transformers (all-MiniLM-L6-v2).
    Generates 384-dimensional vector embeddings locally without external API calls.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            # Lazy loading of sentence-transformers model
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds a list of text strings into vector representations.
        """
        if not texts:
            return []
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Embeds a single query string into a vector representation.
        """
        embedding = self.model.encode(query, show_progress_bar=False)
        return embedding.tolist()

# Singleton instance
embedding_manager = LocalEmbeddingManager()
