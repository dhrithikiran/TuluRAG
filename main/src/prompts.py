# src/prompts.py

EN_PROMPT = """You are an expert assistant using retrieved passages to answer the user's question.

Use ONLY the provided passages. Do NOT hallucinate facts.
If the answer is not present, say "I don't know".

Question:
{question}

Passages (most relevant first):
{passages}

Instructions:
- Identify relevant information from the passages
- Think step by step
- Combine information logically
- Keep reasoning concise

Answer format:
Step-by-step reasoning:
- ...

Final Answer (3–5 sentences):

SOURCES:
- List the passages used
"""


TULU_PROMPT = """You are a helpful assistant that must answer in Tulu. Use the passages below to answer the user's question.
Do not invent facts. If the passages don't contain the answer, say "ನನಗೆ ಗೊತ್ತಿಲ್ಲ" (I don't know) and cite the passages.

ಪ್ರಶ್ನೆ:
{question}

ಪ್ಯಾಥ್‌ಗಳು:
{passages}

ಉತ್ತರ:
"""