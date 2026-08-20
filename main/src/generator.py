# src/generator.py
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_client = None

def get_groq_client():
    global _client
    if _client is None:
        try:
            from groq import Groq
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key or api_key.startswith("gsk_your_key"):
                raise ValueError("GROQ_API_KEY is not configured in .env. Please set a valid Groq API key.")
            _client = Groq(api_key=api_key)
        except ImportError:
            raise ImportError("The 'groq' package is required for generation. Install via: pip install groq")
    return _client

def generate_openai(prompt: str, max_tokens=256, temperature=0.2):
    """Generates a response using the Groq API (Llama 3.1)."""
    client = get_groq_client()
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()

# Alias for generic generator naming
generate_answer = generate_openai