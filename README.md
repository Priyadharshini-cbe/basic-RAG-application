# 📚 Basic RAG Application (Retrieval-Augmented Generation)

A complete, functional **Retrieval-Augmented Generation (RAG)** application built with **Python, FastAPI, PyMuPDF, Sentence-Transformers, ChromaDB, and Google Gemini API**.

---

## 🌟 Key Features

1. **Multi-Page PDF Processing**: PyMuPDF (`fitz`) extracts text across **ALL** pages of uploaded documents and books without skipping content.
2. **Local Text Chunking**: Sliding window algorithm (~900 character chunks with 150 overlap) with metadata tracking (source filename, page number, chunk ID).
3. **Local Vector Embeddings**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) locally to compute 384-dimensional embeddings without calling external embedding APIs.
4. **Persistent Vector Database**: Stores vectors, documents, and page metadata locally using **ChromaDB** (`./chroma_db`).
5. **Google Gemini LLM Integration**: Generates concise, accurate answers using Google's `gemini-2.5-flash` model based strictly on retrieved document context.
6. **Transparent RAG Demonstration**: Frontend UI features a collapsible **"View Retrieved Context"** view displaying retrieved text excerpts, page numbers, and vector similarity relevance scores.

---

## 🏗️ RAG Pipeline Architecture

```
[ PDF Upload ]
      │
      ▼
[ PyMuPDF Text Extraction ] ──► Extracts text from ALL pages (Page 1..N)
      │
      ▼
[ Sliding Window Chunker ]  ──► Chunks (~900 chars, 150 overlap) + Page Metadata
      │
      ▼
[ Sentence-Transformers ]   ──► Local 384-dim Embeddings (all-MiniLM-L6-v2)
      │
      ▼
[ ChromaDB Vector Store ]   ──► Persistent storage in ./chroma_db
      │
      ▼
─── QUESTION ANSWERING ───
      │
[ User Question ] ──► Local Question Embedding ──► Top-K Cosine Similarity Search
      │
      ▼
[ Context & Page Metadata ] ──► Strict Prompt Construction ──► [ Google Gemini API ]
      │
      ▼
[ Answer Output ] + [ Collapsible Retrieved Context Cards (Page #, Similarity %) ]
```

---

## 📁 Project Structure

```
ragmodel/
├── backend/
│   ├── main.py              # FastAPI server & API endpoints (/upload, /ask, /health, /document)
│   ├── requirements.txt     # Backend Python dependencies
│   └── rag/
│       ├── __init__.py
│       ├── pdf_loader.py    # PyMuPDF text extraction across all pages
│       ├── chunker.py       # Sliding-window document chunking with metadata
│       ├── embeddings.py    # Local sentence-transformers model initialization
│       ├── vector_store.py  # Local persistent ChromaDB manager
│       └── generator.py     # Gemini API integration & strict RAG prompt
│
├── frontend/
│   ├── index.html           # Modern single-page web UI layout
│   ├── style.css            # Custom CSS design system with animations
│   └── script.js            # Asynchronous frontend API integration & UI logic
│
├── uploads/                 # Temporary storage for uploaded PDF files
├── chroma_db/               # Local persistent ChromaDB vector store
├── .env.example             # Example environment variables template
├── .gitignore               # Git ignore rules
└── README.md                # Project documentation & run instructions
```

---

## 🚀 Quickstart & Run Instructions (Windows)

### 1. Prerequisites
- Python 3.10+ installed
- Google Gemini API Key ([Get a free key from Google AI Studio](https://aistudio.google.com/))

### 2. Setup Virtual Environment
Open PowerShell in the project directory:

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r backend/requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` or create `.env` in the project root:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
CHROMA_DB_DIR=./chroma_db
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

### 5. Start the Application Server
Run Uvicorn from the project root directory:

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### 6. Open the Web Application
Open your web browser and navigate to:
```
http://127.0.0.1:8000
```

---

## 📡 API Endpoints Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/upload` | Accepts a PDF file, extracts text from ALL pages, chunks text, generates local embeddings, and stores them in ChromaDB. |
| `POST` | `/ask` | Takes a JSON query `{"question": "..."}`, searches ChromaDB for relevant chunks, and returns Gemini's answer with source excerpts. |
| `GET` | `/health` | Returns health status, ChromaDB count, embedding model name, and Gemini API configuration state. |
| `DELETE` | `/document` | Clears all vectors from ChromaDB collection and cleans the upload directory. |

---

## 🧪 Testing the RAG Pipeline

1. **Upload a PDF**: Drag and drop a multi-page PDF into the upload area. Observe the document dashboard displaying:
   - Filename
   - **Total Pages** processed
   - **Chunks Created**
   - **Vectors Stored** in ChromaDB
2. **Ask Questions**:
   - Ask general questions: *"What is the main topic of this document?"*
   - Ask specific questions: *"What does page 3 mention about [topic]?"*
   - Ask out-of-document questions: *"Who won the 1998 World Cup?"*
3. **Verify Hallucination Prevention**: For out-of-document questions, the system responds:
   > *"I couldn't find the answer in the uploaded document."*
4. **Inspect Context**: Click **"▼ View Retrieved Context"** to inspect the exact chunks retrieved from ChromaDB, complete with page numbers and relevance scores.
