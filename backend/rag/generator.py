import os
from dotenv import load_dotenv, find_dotenv

# Ensure .env is explicitly loaded from root or backend directory with override=True
dotenv_file = find_dotenv()
if dotenv_file:
    load_dotenv(dotenv_file, override=True)
else:
    load_dotenv(override=True)

class GeminiGenerator:
    """
    LLM Answer Generator using Google Gemini API.
    Reads GEMINI_API_KEY and GEMINI_MODEL from environment variables.
    """
    def _get_api_key(self) -> str:
        if dotenv_file:
            load_dotenv(dotenv_file, override=True)
        else:
            load_dotenv(override=True)
        key = os.getenv("GEMINI_API_KEY", "").strip().strip('"\'')
        return key

    def _get_model_name(self) -> str:
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip().strip('"\'')
        return model

    def generate_answer(self, question: str, retrieved_chunks: list[dict], history: list[dict] = None) -> str:
        api_key = self._get_api_key()
        model_name = self._get_model_name()

        if not api_key or api_key == "your_gemini_api_key_here":
            return (
                "⚠️ GEMINI_API_KEY is missing or invalid in your .env file.\n\n"
                "To generate answers:\n"
                "1. Open the .env file in the root directory.\n"
                "2. Add your key: GEMINI_API_KEY=your_actual_key_here\n"
                "3. Save the file and resubmit your question."
            )

        if not retrieved_chunks:
            return "I couldn't find the answer in the uploaded document."

        # Format context from retrieved chunks with explicit page metadata
        context_blocks = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            page_num = chunk.get("metadata", {}).get("page", "N/A")
            chunk_text = chunk.get("text", "")
            context_blocks.append(f"[Excerpt {i} (Page {page_num})]:\n{chunk_text}")

        context_text = "\n\n".join(context_blocks)

        # Format previous conversation history if available
        history_text = ""
        if history:
            recent_turns = history[-6:]
            formatted_turns = []
            for turn in recent_turns:
                role = "User" if turn.get("role") == "user" else "Assistant"
                formatted_turns.append(f"{role}: {turn.get('content', '')}")
            if formatted_turns:
                history_text = "PREVIOUS CONVERSATION HISTORY:\n" + "\n".join(formatted_turns) + "\n\n"

        # Strict RAG Prompt Template
        prompt = f"""You are answering questions about the uploaded document in a multi-turn chat.

Use ONLY the provided context to answer the question.

If the answer cannot be found in the provided context, say:
'I couldn't find the answer in the uploaded document.'

Do not invent information.
Do not use outside knowledge.

{history_text}----------------
DOCUMENT CONTEXT:
{context_text}
----------------

CURRENT QUESTION:
{question}
"""

        # Execute Gemini API call with specified GEMINI_MODEL
        try:
            return self._call_gemini_api(api_key, model_name, prompt)
        except Exception as primary_err:
            primary_msg = str(primary_err)
            
            # If the specific model failed with 404/not found, query available models for this API key dynamically
            if "404" in primary_msg or "not found" in primary_msg.lower():
                try:
                    discovered_model, alt_response = self._try_discovered_model(api_key, prompt)
                    return alt_response
                except Exception as disc_err:
                    return f"Error with requested model '{model_name}' ({primary_msg}). Model discovery failed: {str(disc_err)}"
            
            if "API_KEY_INVALID" in primary_msg or "invalid" in primary_msg.lower():
                return "⚠️ Invalid GEMINI_API_KEY. Please verify your API key in the .env file."
                
            return f"Error generating answer with Gemini API ({model_name}): {primary_msg}"

    def _call_gemini_api(self, api_key: str, model_name: str, prompt: str) -> str:
        clean_model = model_name
        if clean_model.startswith("models/"):
            clean_model = clean_model.replace("models/", "")

        # Try standard official google-genai SDK first
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=clean_model,
                contents=prompt
            )
            if response and hasattr(response, "text") and response.text:
                return response.text.strip()
        except Exception as e:
            err_str = str(e)
            if "404" in err_str or "not_found" in err_str.lower() or "invalid" in err_str.lower():
                raise e

        # Fallback to google-generativeai SDK if needed
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import google.generativeai as genai_legacy
            genai_legacy.configure(api_key=api_key)
            model = genai_legacy.GenerativeModel(clean_model)
            response = model.generate_content(prompt)
            return response.text.strip()

    def _try_discovered_model(self, api_key: str, prompt: str) -> tuple[str, str]:
        """Discovers active models that support generateContent for this API key."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import google.generativeai as genai_legacy
            genai_legacy.configure(api_key=api_key)
            
            valid_models = []
            for m in genai_legacy.list_models():
                if "generateContent" in m.supported_generation_methods:
                    model_id = m.name.replace("models/", "")
                    valid_models.append(model_id)

        if not valid_models:
            raise RuntimeError("No models supporting generateContent found for this Gemini API key.")

        # Try discovered models in order
        for target_model in valid_models:
            try:
                res = self._call_gemini_api(api_key, target_model, prompt)
                return target_model, res
            except Exception:
                continue

        raise RuntimeError(f"Failed to generate content with available models: {valid_models}")

gemini_generator = GeminiGenerator()
