# src/pipeline.py

import sys
import os
from groq import Groq
from typing import List, Dict

# Add the root directory to the Python path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from src.retriever import retrieve
from src.reranker import rank
from src.generator import generate_openai
from src.prompts import EN_PROMPT, TULU_PROMPT
from src.utils import clean_text

def format_passages_for_prompt(passages: List[str]) -> str:
    MAX_CHARS = 500  # limit each passage

    formatted = []
    for i, p in enumerate(passages):
        short_p = p[:MAX_CHARS]
        formatted.append(f"Passage {i+1}:\n{short_p}")

    return "\n\n---\n\n".join(formatted)

def classify_query(query: str) -> str:
    """Classifies the query as 'factual' or 'conversational'."""
    client = Groq()
    
    # A simple and effective prompt for classification
    classification_prompt = f"""
    Classify the following user query as either 'factual' or 'conversational'.
    - 'factual' means the user is asking for information that can be looked up.
    - 'conversational' means the user is making small talk, greeting, or asking about the AI itself.

    Query: "{query}"

    Classification:
    """
    
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": classification_prompt}],
            temperature=0.0,
            max_tokens=10
        )
        classification = response.choices[0].message.content.strip().lower()
        if "factual" in classification:
            return "factual"
        return "conversational"
    except Exception:
        # If classification fails, default to factual search
        return "factual"

def run_rag_pipeline(
    query: str,
    language: str = "en",
    retriever_top_k: int = 10,
    reranker_top_k: int = 3
) -> Dict:
    """
    Executes the full RAG pipeline, now with query classification.
    """
    cleaned_query = clean_text(query)

    query_type = "factual"
    # query_type = classify_query(cleaned_query)
    
    if query_type == "conversational":
        print("--- Query classified as conversational. Bypassing RAG. ---")
        client = Groq()
        # Send the query directly to the LLM for a chat response
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": cleaned_query}]
        )
        answer = response.choices[0].message.content.strip()
        return {"answer": answer, "sources": ["This was a conversational query."]}

    print("--- Query classified as factual. Running full RAG pipeline. ---")
    
    # 1. Retrieve
    retrieved_results = retrieve(cleaned_query, top_k=retriever_top_k)
    # ... (the rest of the function remains exactly the same)
    if not retrieved_results:
        return {"answer": "Could not find any relevant passages.", "sources": []}
    
    retrieved_passages = [r[2] for r in retrieved_results]

    # 2. Rerank
    reranked_indices = rank(cleaned_query, retrieved_passages)
    final_passages = [retrieved_passages[i] for i, score in reranked_indices[:reranker_top_k]]

    # 3. Prepare Prompt
    formatted_passages_str = format_passages_for_prompt(final_passages)
    
    if language == "tulu":
        prompt = TULU_PROMPT.format(question=cleaned_query, passages=formatted_passages_str)
    elif language == "both":
        base_prompt = EN_PROMPT.format(question=cleaned_query, passages=formatted_passages_str)
        prompt = "First, answer the user's question in English based on the provided passages. Second, translate your final English answer into Tulu.\n\n" + base_prompt
    else: # Default to English
        prompt = EN_PROMPT.format(question=cleaned_query, passages=formatted_passages_str)
        
    # 4. Generate
    answer = generate_openai(prompt) # This function name is fine, it just calls the Groq model now

    return {
        "answer": answer,
        "sources": final_passages
    }