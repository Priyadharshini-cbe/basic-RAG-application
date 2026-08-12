import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("."))

from backend.main import app

client = TestClient(app)

def test_endpoints():
    print("=== TESTING FASTAPI ENDPOINTS ===")
    
    # 1. Health Check
    res_health = client.get("/health")
    print("GET /health -> Status Code:", res_health.status_code)
    print("Health Data:", res_health.json())
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "healthy"
    assert res_health.json()["gemini_model"] == "gemini-2.5-flash"
    
    # 2. Upload PDF
    test_pdf = os.path.abspath("./test_multipage_doc.pdf")
    with open(test_pdf, "rb") as f:
        res_upload = client.post("/upload", files={"file": ("test_multipage_doc.pdf", f, "application/pdf")})
    print("\nPOST /upload -> Status Code:", res_upload.status_code)
    print("Upload Data:", res_upload.json())
    assert res_upload.status_code == 200
    assert res_upload.json()["page_count"] == 3
    
    # 3. Ask Question
    q_data = {"question": "What is quantum superposition?"}
    res_ask = client.post("/ask", json=q_data)
    print("\nPOST /ask -> Status Code:", res_ask.status_code)
    print("Ask Response:", res_ask.json())
    assert res_ask.status_code == 200
    assert "answer" in res_ask.json()
    assert len(res_ask.json()["sources"]) > 0
    
    print("\n=== FASTAPI ENDPOINT TESTS PASSED SUCCESSFULLY! ===")

if __name__ == "__main__":
    test_endpoints()
