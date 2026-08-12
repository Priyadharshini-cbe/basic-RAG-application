import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from backend.rag.generator import gemini_generator

def test_gemini():
    api_key = gemini_generator._get_api_key()
    model_name = gemini_generator._get_model_name()
    
    print(f"Loaded GEMINI_API_KEY: {api_key[:6]}...{api_key[-4:] if len(api_key)>10 else ''}")
    print(f"Loaded GEMINI_MODEL: {model_name}")
    
    sample_chunks = [
        {
            "text": "The solar system consists of eight planets orbiting the Sun. Jupiter is the largest planet in our solar system.",
            "metadata": {"page": 1, "source": "space_guide.pdf", "chunk_id": "chunk_1"}
        }
    ]
    
    question = "Which is the largest planet in the solar system?"
    print(f"\nSubmitting question: '{question}'")
    answer = gemini_generator.generate_answer(question, sample_chunks)
    
    print("\n--- GEMINI RESPONSE ---")
    print(answer)
    print("------------------------")

if __name__ == "__main__":
    test_gemini()
