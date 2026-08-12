import fitz  # PyMuPDF
import os
import re

def extract_text_from_pdf(pdf_path: str) -> dict:
    """
    Extracts text from ALL pages of a PDF document using PyMuPDF (fitz).
    
    Returns:
        dict: {
            "filename": str,
            "total_pages": int,
            "pages": list[dict], # list of {"page_number": int, "text": str, "char_count": int}
            "total_chars": int
        }
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")
        
    filename = os.path.basename(pdf_path)
    
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Failed to open PDF document '{filename}': {str(e)}")
        
    total_pages = len(doc)
    if total_pages == 0:
        doc.close()
        raise ValueError(f"The PDF document '{filename}' is empty (0 pages).")
        
    pages_data = []
    total_chars = 0
    
    # Iterate through ALL pages of the PDF without stopping early
    for page_index in range(total_pages):
        page = doc[page_index]
        # Extract text from the page
        raw_text = page.get_text("text") or ""
        
        # Basic whitespace cleanup per page
        cleaned_text = re.sub(r'[ \t]+', ' ', raw_text).strip()
        
        char_count = len(cleaned_text)
        total_chars += char_count
        
        pages_data.append({
            "page_number": page_index + 1,  # 1-indexed for human readability
            "text": cleaned_text,
            "char_count": char_count
        })
        
    doc.close()
    
    if total_chars == 0:
        raise ValueError(f"No extractable text found in '{filename}'. It may contain only scanned images or form elements.")
        
    return {
        "filename": filename,
        "total_pages": total_pages,
        "pages": pages_data,
        "total_chars": total_chars
    }
