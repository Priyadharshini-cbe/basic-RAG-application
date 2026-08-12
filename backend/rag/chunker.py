import re

def create_chunks(doc_data: dict, chunk_size: int = 900, chunk_overlap: int = 150) -> list[dict]:
    """
    Splits all extracted text across ALL pages of a document into overlapping chunks.
    
    Args:
        doc_data (dict): The output from pdf_loader.extract_text_from_pdf
        chunk_size (int): Target maximum characters per chunk (approx 800-1000)
        chunk_overlap (int): Overlap character length between consecutive chunks (approx 100-200)
        
    Returns:
        list[dict]: List of chunk objects containing chunk_id, text, and metadata
    """
    filename = doc_data.get("filename", "document.pdf")
    pages = doc_data.get("pages", [])
    
    chunks = []
    chunk_counter = 0
    
    for page in pages:
        page_num = page["page_number"]
        page_text = page["text"]
        
        if not page_text:
            continue
            
        # Clean extra newlines & blank spaces inside page text
        cleaned_text = re.sub(r'\n+', '\n', page_text).strip()
        
        # If page text is smaller than or equal to chunk_size, keep it as one chunk
        if len(cleaned_text) <= chunk_size:
            chunk_counter += 1
            chunk_id = f"chunk_{chunk_counter}"
            chunks.append({
                "chunk_id": chunk_id,
                "chunk_index": chunk_counter - 1,
                "text": cleaned_text,
                "metadata": {
                    "source": filename,
                    "page": page_num,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_counter - 1
                }
            })
            continue
            
        # Sliding window over page text using paragraph/sentence boundaries where possible
        start = 0
        text_length = len(cleaned_text)
        
        while start < text_length:
            end = start + chunk_size
            
            # If not at the end of the text, attempt to break at a paragraph/sentence boundary
            if end < text_length:
                # Look for end of sentence (period, question mark, newline) within last 150 chars of window
                boundary = max(
                    cleaned_text.rfind('. ', start, end),
                    cleaned_text.rfind('\n', start, end),
                    cleaned_text.rfind('? ', start, end)
                )
                if boundary != -1 and boundary > start + (chunk_size // 2):
                    end = boundary + 1
                    
            chunk_text = cleaned_text[start:end].strip()
            
            if chunk_text:
                chunk_counter += 1
                chunk_id = f"chunk_{chunk_counter}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_counter - 1,
                    "text": chunk_text,
                    "metadata": {
                        "source": filename,
                        "page": page_num,
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_counter - 1
                    }
                })
                
            # Move start index forward with overlap
            if end >= text_length:
                break
            start = end - chunk_overlap
            
    return chunks
