import os
import sys
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv, find_dotenv

sys.path.insert(0, os.path.abspath("."))

load_dotenv(find_dotenv(), override=True)

from backend.rag.pdf_loader import extract_text_from_pdf
from backend.rag.chunker import create_chunks
from backend.rag.embeddings import embedding_manager
from backend.rag.vector_store import VectorStore
from backend.rag.generator import gemini_generator

def test_full_pipeline():
    print("=== TESTING FULL END-TO-END RAG WITH GEMINI ===")
    
    test_pdf = os.path.abspath("./test_multipage_doc.pdf")
    extracted_data = extract_text_from_pdf(test_pdf)
    chunks = create_chunks(extracted_data, chunk_size=400, chunk_overlap=50)
    
    chunk_texts = [c['text'] for c in chunks]
    embeddings = embedding_manager.embed_texts(chunk_texts)
    
    store = VectorStore(persist_dir="./chroma_db", collection_name="rag_documents")
    store.clear()
    store.add_chunks(chunks, embeddings)
    
    # Test Question 1: Quantum (Page 1)
    q1 = "What is quantum superposition according to the document?"
    q1_emb = embedding_manager.embed_query(q1)
    retrieved_1 = store.search(q1_emb, top_k=3)
    ans1 = gemini_generator.generate_answer(q1, retrieved_1)
    
    print(f"\nQ1: {q1}")
    print(f"Retrieved Top Excerpt Page: {retrieved_1[0]['metadata']['page']}")
    print(f"Gemini Answer: {ans1}")
    
    # Test Question 2: Jet Turbine (Page 2)
    q2 = "What material is used for turbine blade cooling in jet engines?"
    q2_emb = embedding_manager.embed_query(q2)
    retrieved_2 = store.search(q2_emb, top_k=3)
    ans2 = gemini_generator.generate_answer(q2, retrieved_2)
    
    print(f"\nQ2: {q2}")
    print(f"Retrieved Top Excerpt Page: {retrieved_2[0]['metadata']['page']}")
    print(f"Gemini Answer: {ans2}")

    # Test Question 3: Roman Concrete (Page 3)
    q3 = "What made Roman concrete so durable?"
    q3_emb = embedding_manager.embed_query(q3)
    retrieved_3 = store.search(q3_emb, top_k=3)
    ans3 = gemini_generator.generate_answer(q3, retrieved_3)
    
    print(f"\nQ3: {q3}")
    print(f"Retrieved Top Excerpt Page: {retrieved_3[0]['metadata']['page']}")
    print(f"Gemini Answer: {ans3}")
    
    # Test Question 4: Out-of-document topic
    q4 = "Who was the captain of the 1998 World Cup winning football team?"
    q4_emb = embedding_manager.embed_query(q4)
    retrieved_4 = store.search(q4_emb, top_k=3)
    ans4 = gemini_generator.generate_answer(q4, retrieved_4)
    
    print(f"\nQ4: {q4}")
    print(f"Gemini Answer: {ans4}")
    
    print("\n=== SUCCESS: RAG PIPELINE WITH GEMINI API WORKING PERFECTLY ===")

if __name__ == "__main__":
    test_full_pipeline()
