import os
import sys

# Ensure backend package can be imported
sys.path.insert(0, os.path.abspath("."))

from backend.rag.pdf_loader import extract_text_from_pdf
from backend.rag.chunker import create_chunks
from backend.rag.embeddings import embedding_manager
from backend.rag.vector_store import VectorStore

def test_pipeline():
    print("=== STARTING END-TO-END RAG PIPELINE TEST ===")
    
    test_pdf = os.path.abspath("./test_multipage_doc.pdf")
    assert os.path.exists(test_pdf), f"Test PDF not found at {test_pdf}"
    
    # Step 1: Text Extraction across ALL pages
    print("\n1. Testing PDF Text Extraction...")
    extracted_data = extract_text_from_pdf(test_pdf)
    print(f"   Filename: {extracted_data['filename']}")
    print(f"   Total Pages Extracted: {extracted_data['total_pages']}")
    print(f"   Total Characters Extracted: {extracted_data['total_chars']}")
    
    assert extracted_data['total_pages'] == 3, f"Expected 3 pages, got {extracted_data['total_pages']}"
    assert len(extracted_data['pages']) == 3, f"Expected 3 page objects, got {len(extracted_data['pages'])}"
    print("   [PASS] PDF extraction successfully processed ALL 3 pages.")
    
    # Step 2: Text Chunking
    print("\n2. Testing Text Chunking...")
    chunks = create_chunks(extracted_data, chunk_size=400, chunk_overlap=50)
    print(f"   Total Chunks Created: {len(chunks)}")
    
    pages_found = set(c['metadata']['page'] for c in chunks)
    print(f"   Pages represented in chunks: {pages_found}")
    assert pages_found == {1, 2, 3}, f"Expected chunks from pages {{1, 2, 3}}, got {pages_found}"
    print("   [PASS] Chunker preserved metadata across all pages.")
    
    # Step 3: Local Embeddings
    print("\n3. Testing Local Embeddings (all-MiniLM-L6-v2)...")
    texts = [c['text'] for c in chunks]
    embeddings = embedding_manager.embed_texts(texts)
    print(f"   Generated {len(embeddings)} embedding vectors.")
    assert len(embeddings) == len(chunks), "Embedding count mismatch."
    assert len(embeddings[0]) == 384, f"Expected 384 dimensions, got {len(embeddings[0])}"
    print("   [PASS] Local embeddings generated successfully with dimension 384.")
    
    # Step 4: ChromaDB Persistent Storage & Vector Retrieval
    print("\n4. Testing ChromaDB Vector Store & Multi-Page Similarity Search...")
    store = VectorStore(persist_dir="./chroma_db", collection_name="test_collection")
    store.clear()
    stored_count = store.add_chunks(chunks, embeddings)
    print(f"   Stored {stored_count} chunks in ChromaDB.")
    
    # Query 1: Information located on Page 1 (Quantum)
    q1 = "How do qubits differ from classical bits?"
    q1_emb = embedding_manager.embed_query(q1)
    res1 = store.search(q1_emb, top_k=2)
    print(f"\n   Query 1: '{q1}'")
    print(f"   Top Match Page: {res1[0]['metadata']['page']} (Similarity: {res1[0]['similarity']})")
    assert res1[0]['metadata']['page'] == 1, f"Expected Page 1 for quantum query, got Page {res1[0]['metadata']['page']}"
    assert "superposition" in res1[0]['text'].lower()
    
    # Query 2: Information located on Page 2 (Jet Engine)
    q2 = "What material is used for thermal barrier coatings in jet engine turbine blades?"
    q2_emb = embedding_manager.embed_query(q2)
    res2 = store.search(q2_emb, top_k=2)
    print(f"\n   Query 2: '{q2}'")
    print(f"   Top Match Page: {res2[0]['metadata']['page']} (Similarity: {res2[0]['similarity']})")
    assert res2[0]['metadata']['page'] == 2, f"Expected Page 2 for jet engine query, got Page {res2[0]['metadata']['page']}"
    assert "yttria-stabilized zirconia" in res2[0]['text'].lower()
    
    # Query 3: Information located on Page 3 (Ancient Rome)
    q3 = "What material allowed Ancient Roman concrete to be so durable?"
    q3_emb = embedding_manager.embed_query(q3)
    res3 = store.search(q3_emb, top_k=2)
    print(f"\n   Query 3: '{q3}'")
    print(f"   Top Match Page: {res3[0]['metadata']['page']} (Similarity: {res3[0]['similarity']})")
    assert res3[0]['metadata']['page'] == 3, f"Expected Page 3 for Ancient Rome query, got Page {res3[0]['metadata']['page']}"
    assert "volcanic ash" in res3[0]['text'].lower()
    
    print("\n   [PASS] Vector similarity search correctly retrieved relevant chunks from different pages of the multi-page document!")
    print("\n=== ALL TESTS PASSED SUCCESSFULLY! ===")

if __name__ == "__main__":
    test_pipeline()
