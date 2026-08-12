import os
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from backend.rag.pdf_loader import extract_text_from_pdf
from backend.rag.chunker import create_chunks
from backend.rag.embeddings import embedding_manager
from backend.rag.vector_store import VectorStore
from backend.rag.generator import gemini_generator

from dotenv import load_dotenv, find_dotenv

# Load environment variables explicitly with override=True
dotenv_file = find_dotenv()
if dotenv_file:
    load_dotenv(dotenv_file, override=True)
else:
    load_dotenv(override=True)

UPLOAD_DIR = os.path.abspath("./uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Vector Store
vector_store = VectorStore(persist_dir="./chroma_db", collection_name="rag_documents")

app = FastAPI(
    title="Basic RAG Application API",
    description="Local Retrieval-Augmented Generation API using FastAPI, PyMuPDF, Sentence-Transformers, ChromaDB, and Gemini API",
    version="1.0.0"
)

# CORS setup for local frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    question: str
    history: list[dict] = []

@app.get("/health")
def health_check():
    """Returns system health, ChromaDB statistics, and Gemini API configuration state."""
    stats = vector_store.get_stats()
    key = os.getenv("GEMINI_API_KEY", "").strip().strip('"\'')
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip().strip('"\'')
    api_key_set = bool(key and key != "your_gemini_api_key_here")
    
    return {
        "status": "healthy",
        "chroma_db": stats,
        "gemini_api_configured": api_key_set,
        "gemini_model": model,
        "embedding_model": embedding_manager.model_name
    }

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Uploads a PDF file, extracts text from ALL pages, splits into overlapping chunks,
    generates local vector embeddings, and stores them in ChromaDB.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only .pdf files are supported."
        )
        
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    
    try:
        # Save uploaded PDF to uploads directory
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Step 1: Extract text from ALL pages using PyMuPDF
        extracted_data = extract_text_from_pdf(save_path)
        
        # Step 2: Create chunks across all extracted pages
        chunks = create_chunks(extracted_data, chunk_size=900, chunk_overlap=150)
        
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No text chunks could be extracted from the document."
            )
            
        # Step 3: Generate local vector embeddings using sentence-transformers
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embedding_manager.embed_texts(chunk_texts)
        
        # Step 4: Clear existing documents and store new chunks in ChromaDB
        vector_store.clear()
        stored_count = vector_store.add_chunks(chunks, embeddings)
        
        return {
            "status": "success",
            "filename": extracted_data["filename"],
            "page_count": extracted_data["total_pages"],
            "chunk_count": len(chunks),
            "stored_count": stored_count,
            "total_chars": extracted_data["total_chars"],
            "message": f"Successfully processed '{extracted_data['filename']}' across all {extracted_data['total_pages']} pages ({stored_count} chunks indexed)."
        }
        
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the PDF: {str(e)}"
        )

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """
    Retrieves top relevant chunks from ChromaDB for the user's question,
    formats context, and generates an answer using Google Gemini API.
    """
    query_text = request.question.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question text cannot be empty."
        )
        
    stats = vector_store.get_stats()
    if stats["stored_chunks"] == 0:
        return {
            "question": query_text,
            "answer": "No document has been uploaded or indexed yet. Please upload a PDF document first.",
            "sources": []
        }
        
    try:
        # Step 1: Embed the user's question locally
        query_embedding = embedding_manager.embed_query(query_text)
        
        # Step 2: Search ChromaDB across ALL stored chunks in the collection (top_k = 4)
        retrieved_chunks = vector_store.search(query_embedding, top_k=4)
        
        # Step 3: Generate answer using Gemini API with retrieved context and history
        answer = gemini_generator.generate_answer(query_text, retrieved_chunks, history=request.history)
        
        return {
            "question": query_text,
            "answer": answer,
            "sources": retrieved_chunks
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error answering question: {str(e)}"
        )

@app.delete("/document")
async def clear_document():
    """Clears all stored document vectors from ChromaDB and deletes uploaded files."""
    vector_store.clear()
    
    if os.path.exists(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            file_path = os.path.join(UPLOAD_DIR, f)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception:
                pass
                
    return {"status": "success", "message": "Document vector collection and uploads cleared successfully."}

# Mount static frontend directory at workspace root / frontend if directory exists
frontend_path = os.path.abspath("./frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
