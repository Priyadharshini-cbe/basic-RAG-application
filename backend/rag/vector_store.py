import os
import chromadb

class VectorStore:
    """
    Manages local persistent vector storage using ChromaDB.
    Database directory: ./chroma_db
    """
    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "rag_documents"):
        self.persist_dir = os.path.abspath(persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # Initialize persistent Chroma client
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]):
        """
        Adds document chunks and their local embeddings to the Chroma collection.
        """
        if not chunks or not embeddings:
            return 0
            
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )
        return len(chunks)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        """
        Performs vector similarity search across ALL stored chunks in ChromaDB.
        
        Returns:
            list[dict]: Retrieved top_k chunks sorted by relevance with metadata and similarity scores.
        """
        count = self.collection.count()
        if count == 0:
            return []
            
        actual_k = min(top_k, count)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=actual_k,
            include=["documents", "metadatas", "distances"]
        )
        
        retrieved_sources = []
        if results and results.get("documents"):
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0] if "distances" in results else [0.0] * len(docs)
            
            for i in range(len(docs)):
                dist = float(distances[i])
                # Convert cosine distance to visual similarity score (0 to 1 scale)
                similarity = round(max(0.0, 1.0 - dist), 4)
                
                retrieved_sources.append({
                    "chunk_id": metas[i].get("chunk_id", f"chunk_{i}"),
                    "text": docs[i],
                    "metadata": metas[i],
                    "distance": round(dist, 4),
                    "similarity": similarity
                })
                
        return retrieved_sources

    def clear(self):
        """
        Clears all indexed chunks from the current vector collection.
        """
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def get_stats(self) -> dict:
        """
        Returns stats about stored chunks in ChromaDB.
        """
        return {
            "collection_name": self.collection_name,
            "stored_chunks": self.collection.count(),
            "persist_dir": self.persist_dir
        }
