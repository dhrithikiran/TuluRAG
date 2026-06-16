# TuluRAG — Retrieval-Augmented Generation for Endangered Language Preservation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RAG](https://img.shields.io/badge/Architecture-RAG-green)](https://github.com/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-orange)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.1-purple)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A production-style **Retrieval-Augmented Generation (RAG)** system that answers questions about the **Tulu language and culture** using a curated corpus of Tulu texts — with **source citations**, **cross-encoder reranking**, and a **Streamlit** web interface.

**Built for:** language preservation · low-resource NLP · grounded Q&A · academic & portfolio projects

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Repository Contents](#repository-contents)
- [Fresh Setup Guide](#fresh-setup-guide)
- [Data Preparation](#data-preparation)
- [Running the Project](#running-the-project)
- [Example Usage](#example-usage)
- [Challenges Faced](#challenges-faced)
- [Future Improvements](#future-improvements)
- [Explaining This Project in Interviews](#explaining-this-project-in-interviews)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

### The Problem

**Tulu** (`tcy`) is a Dravidian language spoken by approximately **2 million people** in coastal Karnataka, India. Despite its rich oral and literary tradition, Tulu remains a **low-resource language** in the NLP ecosystem:

| Challenge | Impact |
|-----------|--------|
| Limited digital corpora | Few training examples for models |
| Sparse annotated datasets | Hard to fine-tune or evaluate |
| Minimal LLM coverage | General models hallucinate about Tulu |
| Endangered-language status | Cultural knowledge at risk of being lost |

When users ask questions about Tulu grammar, history, folklore, or Wikipedia content, generic LLMs often **invent facts** or provide vague, unverifiable answers.

### Why This Project Matters

**TuluRAG** addresses this by grounding every answer in a **retrieved knowledge base** of real Tulu texts — Wikipedia articles, Bible translations, news, and folklore — rather than relying on the LLM's parametric memory alone.

This project demonstrates how modern RAG techniques can be applied to **endangered and low-resource languages**, making cultural knowledge:

- **Searchable** — semantic retrieval over a Tulu corpus
- **Verifiable** — source passages shown alongside every answer
- **Accessible** — questions in English, Tulu, or both

### Who Is This For?

| Audience | Use Case |
|----------|----------|
| Tulu speakers & learners | Explore language and culture with cited sources |
| Researchers & linguists | Query preserved texts interactively |
| Developers | Fork and adapt the pipeline for other low-resource languages |
| Recruiters & evaluators | Review a full-stack NLP + LLM portfolio project |

---

## Features

### ✅ Implemented

| Feature | Description |
|---------|-------------|
| **Two-stage retrieval** | Bi-encoder (FAISS) for fast recall + cross-encoder for precision reranking |
| **Grounded answer generation** | Groq Llama 3.1 generates answers strictly from retrieved passages |
| **Multi-language output** | Respond in English, Tulu, or bilingual (English + Tulu translation) |
| **Source transparency** | Retrieved passages displayed in an expandable "Show Sources" panel |
| **Configurable pipeline** | Adjustable Retriever Top-K (5–50) and Reranker Top-K (1–10) via UI sliders |
| **Model caching** | Sentence-transformer and cross-encoder models cached with `@st.cache_resource` |
| **Offline index builder** | Scripts to merge datasets, embed passages, and build a FAISS index |
| **Hallucination-aware prompts** | Prompts instruct the LLM to say "I don't know" when context is insufficient |
| **Streamlit web UI** | Clean, interactive interface — no separate frontend required |

### 🔜 Planned / Partially Implemented

| Feature | Status |
|---------|--------|
| **Intelligent query routing** | `classify_query()` implemented in `pipeline.py` but currently **disabled** — all queries use the RAG path |
| **Self-correcting fallback** | Designed (README + architecture) but **not yet wired** — no automatic fallback to general LLM knowledge when retrieval fails |
| **Metadata-aware UI** | `source`, `title`, and `url` fields exist in JSONL but are not displayed in the UI |
| **Conversation memory** | Single-turn Q&A only |
| **Automated evaluation** | No RAGAS / recall@K metrics pipeline yet |
| **LaBSE / multilingual embeddings** | Explored in `test_retrieval.py`; production uses `all-MiniLM-L6-v2` |

---

## Architecture

### Online Query Pipeline

```mermaid
flowchart LR
    User([👤 User]) --> UI[Streamlit UI<br/>app/app.py]
    UI --> Pipeline[pipeline.py<br/>run_rag_pipeline]

    Pipeline --> Clean[clean_text]
    Clean --> Retrieve[retriever.py<br/>Bi-encoder + FAISS]
    Retrieve --> Rerank[reranker.py<br/>Cross-encoder]
    Rerank --> Prompt[prompts.py<br/>EN / Tulu / Both]
    Prompt --> LLM[generator.py<br/>Groq Llama 3.1]
    LLM --> Response([📝 Answer + Sources])

    subgraph Storage["File Storage"]
        JSONL[(all_passages.jsonl)]
        FAISS[(faiss_index.bin)]
    end

    JSONL --> Retrieve
    FAISS --> Retrieve
```

### Offline Indexing Workflow

```mermaid
flowchart TB
    subgraph Sources["Raw Data Sources"]
        W[passages.jsonl<br/>Wiki / News / Web]
        B[bible_passages.jsonl<br/>Bible translations]
    end

    W --> Merge[build_full_dataset.py]
    B --> Merge
    Merge --> ALL[(all_passages.jsonl)]

    ALL --> Embed[embed_index.py<br/>all-MiniLM-L6-v2]
    Embed --> NPY[(embeddings.npy)]
    Embed --> IDX[(faiss_index.bin<br/>IndexFlatL2)]

    IDX --> Ready[✅ Ready for retrieval]
    NPY --> Ready
```

### Design Rationale

| Stage | Why two stages? |
|-------|-----------------|
| **Bi-encoder retrieval** | Embeds query and documents independently — fast over thousands of passages |
| **Cross-encoder reranking** | Jointly scores (query, passage) pairs — slower but far more accurate |
| **LLM generation** | Synthesizes a natural-language answer from top passages only |

---

## Technology Stack

| Component | Technology | Why Chosen |
|-----------|------------|------------|
| **Language** | Python 3.8+ | Standard for ML/NLP pipelines |
| **UI** | [Streamlit](https://streamlit.io/) | Rapid prototyping; built-in caching; no frontend boilerplate |
| **Embeddings** | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Fast, lightweight (384-dim); reasonable multilingual support |
| **Reranker** | [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | MS MARCO-trained; strong query–document relevance scoring |
| **Vector store** | [FAISS](https://github.com/facebookresearch/faiss) (`IndexFlatL2`) | Industry-standard; exact search; simple to build and persist |
| **LLM inference** | [Groq API](https://groq.com/) — `llama-3.1-8b-instant` | Low-latency open-source model hosting; free tier available |
| **Deep learning backend** | PyTorch | Required by sentence-transformers |
| **Config / secrets** | python-dotenv | Loads `GROQ_API_KEY` from `.env` safely |
| **Data format** | JSONL | Line-delimited JSON; easy to stream, append, and inspect |

> **Note:** Use `faiss-gpu` instead of `faiss-cpu` in `requirements.txt` if you have a compatible NVIDIA GPU and CUDA installed.

---

## Project Structure

All application code lives in the `main/` directory.

```
Tulu-Rag-System/
├── README.md                          # ← You are here (project documentation)
└── main/
    ├── app/
    │   └── app.py                     # ★ Streamlit entry point — web UI
    ├── src/
    │   ├── pipeline.py                # ★ Core orchestrator — run_rag_pipeline()
    │   ├── retriever.py               # FAISS vector search + bi-encoder
    │   ├── reranker.py                # Cross-encoder reranking
    │   ├── generator.py               # Groq LLM wrapper
    │   ├── prompts.py                 # English & Tulu prompt templates
    │   ├── utils.py                   # JSONL I/O, text cleaning
    │   ├── embed_index.py             # ★ Offline — build FAISS index
    │   ├── build_full_dataset.py      # ★ Offline — merge source JSONL files
    │   ├── debug_dataset.py           # Utility — count passages by source
    │   ├── rag.py                     # Legacy alternate RAG API (not used by UI)
    │   └── test_retrieval.py          # Dev script for retrieval testing
    ├── data/
    │   ├── raw/                       # ✅ Tracked — original source texts
    │   │   ├── wiki/                  # Tulu Wikipedia article .txt files
    │   │   └── bible/                 # Bible chapter .txt files
    │   ├── processed/
    │   │   ├── passages.jsonl         # ✅ Tracked — curated wiki/news/web passages
    │   │   ├── bible_passages.jsonl   # ✅ Tracked — curated Bible passages
    │   │   ├── all_passages.jsonl     # ❌ Generated — merged knowledge base
    │   │   ├── embeddings.npy         # ❌ Generated — embedding matrix
    │   │   └── faiss_index.bin        # ❌ Generated — FAISS vector index
    │   └── final/                     # Optional train/valid splits
    ├── requirements.txt               # Python dependencies
    ├── .env                           # GROQ_API_KEY (create locally, gitignored)
    └── .gitignore
```

### Key Entry Points

| File | Command | Purpose |
|------|---------|---------|
| `main/app/app.py` | `streamlit run app/app.py` | Launch the web application |
| `main/src/build_full_dataset.py` | `python src/build_full_dataset.py` | Merge source JSONL into `all_passages.jsonl` |
| `main/src/embed_index.py` | `python src/embed_index.py` | Embed passages and build FAISS index |

---

## How It Works

### Step-by-Step RAG Pipeline

When a user submits a question, `run_rag_pipeline()` in `pipeline.py` executes the following:

#### 1. Query Preprocessing

```python
cleaned_query = clean_text(query)  # strip whitespace, collapse spaces
```

#### 2. Semantic Retrieval (`retriever.py`)

- Loads (cached) `all-MiniLM-L6-v2`, FAISS index, and passage texts
- Encodes the query into a **384-dimensional vector**
- Runs **L2 nearest-neighbor search** on FAISS `IndexFlatL2`
- Returns top-K candidates as `(index, distance, passage_text)` tuples

```python
q_vec = model.encode([query], convert_to_numpy=True)
D, I = index.search(q_vec.astype('float32'), top_k)
```

#### 3. Cross-Encoder Reranking (`reranker.py`)

- Scores each `(query, passage)` pair with `ms-marco-MiniLM-L-6-v2`
- Sorts candidates by relevance score (descending)
- Keeps the top-N passages (default: 5)

```python
scores = model.predict([[query, candidate] for candidate in candidates])
```

#### 4. Prompt Construction (`prompts.py`)

- Truncates each passage to **500 characters** to fit context window
- Selects prompt template based on language mode:
  - `en` → `EN_PROMPT` (English answer with step-by-step reasoning)
  - `tulu` → `TULU_PROMPT` (answer must be in Tulu script)
  - `both` → English answer + Tulu translation

Prompts enforce strict grounding:

> *"Use ONLY the provided passages. Do NOT hallucinate facts. If the answer is not present, say 'I don't know'."*

#### 5. Answer Generation (`generator.py`)

- Sends the formatted prompt to **Groq** (`llama-3.1-8b-instant`)
- Parameters: `temperature=0.2`, `max_tokens=256`
- Returns the generated answer string

#### 6. Response Assembly

```python
return {"answer": answer, "sources": final_passages}
```

The Streamlit UI renders the answer and exposes source passages in an expandable panel.

---

## Repository Contents

This repository uses a **source-in-Git, artifacts-local** strategy: raw datasets and application code are version-controlled; indexing outputs are generated on each machine.

### ✅ Included in the Repository

| Category | Paths | Description |
|----------|-------|-------------|
| **Source code** | `main/app/`, `main/src/` | Streamlit UI, RAG pipeline, indexing scripts |
| **Raw datasets** | `main/data/processed/passages.jsonl` | Curated wiki, news, and web passages |
| **Raw datasets** | `main/data/processed/bible_passages.jsonl` | Curated Bible translation passages |
| **Raw source texts** | `main/data/raw/wiki/`, `main/data/raw/bible/` | Original `.txt` files used to build JSONL corpora |
| **Configuration templates** | `main/.env.example`, `main/requirements.txt` | Dependency list and environment variable template |
| **Documentation** | `README.md`, `LICENSE` | Project docs and license |

### ❌ Not Included in the Repository

These files are **generated locally** by the indexing pipeline and listed in `main/.gitignore`:

| File | Generated By | Purpose |
|------|--------------|---------|
| `data/processed/all_passages.jsonl` | `build_full_dataset.py` | Merged knowledge base from source JSONL files |
| `data/processed/embeddings.npy` | `embed_index.py` | NumPy matrix of passage embeddings (384-dim × N) |
| `data/processed/faiss_index.bin` | `embed_index.py` | FAISS vector index for semantic search |

**Why generated files are excluded from Git:**

- **Large size** — embedding matrices and FAISS indexes can be tens to hundreds of MB
- **Reproducible** — fully determined by source JSONL + `embed_index.py` (same model, same input → same output)
- **Reduces repository bloat** — keeps clones fast and diffs readable
- **Easier collaboration** — contributors edit source JSONL; everyone rebuilds indexes locally after pulling

> After cloning, you **must** run the two indexing scripts before launching the app. See [Fresh Setup Guide](#fresh-setup-guide).

---

## Fresh Setup Guide

Complete onboarding flow for a new developer. All commands run from the `main/` directory.

### Prerequisites

- **Python 3.8+**
- **Git**
- **Groq API key** — free at [console.groq.com](https://console.groq.com/)
- **~2 GB disk space** for Hugging Face model downloads (cached on first run)
- **Internet connection** for model download and Groq API calls

### Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/Tulu-Rag-System.git
cd Tulu-Rag-System/main
```

Raw datasets (`passages.jsonl`, `bible_passages.jsonl`, and `data/raw/`) are included in the clone.

### Step 2 — Install dependencies

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3 — Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```env
GROQ_API_KEY="gsk_YourSecretGroqApiKeyHere"
```

> ⚠️ **Never commit `.env` to version control.** It is listed in `.gitignore`.

### Step 4 — Generate the merged dataset

```bash
python src/build_full_dataset.py
```

**Generates:** `data/processed/all_passages.jsonl`

### Step 5 — Generate embeddings and FAISS index

```bash
python src/embed_index.py
```

**Generates:**

```text
data/processed/embeddings.npy
data/processed/faiss_index.bin
```

> **First run note:** This step downloads `all-MiniLM-L6-v2` from Hugging Face and may take several minutes depending on your connection.

### Step 6 — Run the Streamlit app

```bash
streamlit run app/app.py
```

Open **http://localhost:8501** in your browser.

---

## Data Preparation

The indexing pipeline is a two-step process that transforms **tracked source JSONL** into **local vector-search artifacts**.

```mermaid
flowchart LR
    A[passages.jsonl<br/>✅ in Git] --> M[build_full_dataset.py]
    B[bible_passages.jsonl<br/>✅ in Git] --> M
    M --> C[all_passages.jsonl<br/>❌ local only]
    C --> E[embed_index.py]
    E --> D[embeddings.npy<br/>❌ local only]
    E --> F[faiss_index.bin<br/>❌ local only]
    F --> G[Streamlit RAG App]
```

### Source files (committed)

| File | Description |
|------|-------------|
| `data/processed/passages.jsonl` | Wiki, news, and web passages (`source`: `wiki`, `news`, etc.) |
| `data/processed/bible_passages.jsonl` | Bible translation passages (`source`: `bible`) |
| `data/raw/wiki/*.txt` | Raw Tulu Wikipedia article text files |
| `data/raw/bible/*.txt` | Raw Bible chapter text files |

### JSONL schema

Each line in a source passages file is a JSON object:

```json
{
  "text": "Passage content in Tulu or English...",
  "source": "wiki",
  "title": "Article title (optional)",
  "chunk_id": 0,
  "url": "https://example.com (optional)"
}
```

Only the `text` field is used at retrieval time. Metadata fields are preserved for future filtering and UI improvements.

### Step 1 — Merge source datasets

```bash
python src/build_full_dataset.py
```

Reads `passages.jsonl` and `bible_passages.jsonl`, concatenates them, and writes:

```text
data/processed/all_passages.jsonl
```

**Expected output:**

```
Created data/processed/all_passages.jsonl with 2766 total passages.
```

### Step 2 — Embed passages and build the index

```bash
python src/embed_index.py
```

Reads `all_passages.jsonl`, embeds each passage with `all-MiniLM-L6-v2`, and writes:

```text
data/processed/embeddings.npy
data/processed/faiss_index.bin
```

**Expected output:**

```
Model loaded.
Loaded 2766 text chunks.
Embeddings saved to data/processed/embeddings.npy
FAISS index saved to data/processed/faiss_index.bin
```

### Verify your dataset

```bash
python src/debug_dataset.py
```

Example output:

```
Bible passages: 450
Wiki passages: 2100
News passages: 216
Unknown: 0
```

### When to rebuild

| Change | Rebuild step |
|--------|--------------|
| Edited `passages.jsonl` or `bible_passages.jsonl` | Step 1, then Step 2 |
| Changed embedding model in `embed_index.py` | Step 2 only |
| Pulled updated source JSONL from Git | Step 1, then Step 2 |

---

## Running the Project

From the `main/` directory (with your virtual environment activated):

```bash
streamlit run app/app.py
```

**Expected terminal output:**

```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open **http://localhost:8501** in your browser.

> **First run note:** The first query will take 15–30 seconds while sentence-transformer and cross-encoder models download and load. Subsequent queries are significantly faster due to Streamlit caching.

### Troubleshooting

| Error | Fix |
|-------|-----|
| `FileNotFoundError: faiss_index.bin` | Run `python src/embed_index.py` after building `all_passages.jsonl` |
| `AuthenticationError` from Groq | Check `GROQ_API_KEY` in `.env` |
| Empty answers / no passages | Ensure `all_passages.jsonl` is not empty |
| Slow first query | Normal — models download on first run; wait and retry |

---

## Example Usage

### Sample Questions

| Language Mode | Example Question |
|---------------|-----------------|
| English | *What is Tulu Wikipedia?* |
| English | *Tell me about Tulu culture and traditions.* |
| Tulu | *ತುಳು ಬಾಸೆದ್ ಬಗೆ ಏಂಡ್?* |
| Both | *Who speaks Tulu and where is it spoken?* |

### Example Response (English mode)

**Question:** *What is Tulu Wikipedia?*

**Answer:**

```
Step-by-step reasoning:
- Passage 1 describes Tulu Wikipedia as a free, collaborative encyclopedia
  written in the Tulu language using Kannada script.
- It is part of the global Wikipedia project and covers topics from culture
  to science in Tulu.

Final Answer:
Tulu Wikipedia (ತುಳು ವಿಕಿಪೀಡಿಯ) is a free, community-edited encyclopedia
written in the Tulu language. It uses Kannada script for writing and covers
a wide range of topics including Tulu culture, geography, and science.
It is an open resource that anyone can read and contribute to.

SOURCES:
- Passage 1, Passage 2
```

**Sources (expandable panel):**

```
Source 1:
ವಿಕಿಪೀಡಿಯಗ್ ಸ್ವಾಗತ, ಈ ಸೊತಂತ್ರ ವಿಶ್ವಕೋಸೊನು ಏರ್ಲಾ ಸಂಪೊಲಿಪೊಲಿ...
```

---

## Challenges Faced

### Low-Resource Language Challenges

- **Scarce corpora:** Tulu has far less digital text than Hindi or English. The knowledge base was assembled from Wikipedia (`20231101.tcy`), Bible translations, and web-scraped news/folklore.
- **Script complexity:** Tulu is written in Kannada script, which adds tokenization and encoding challenges for standard English-centric models.
- **No native Tulu LLM:** Generation relies on a general multilingual LLM (Llama 3.1) prompted to respond in Tulu — quality depends heavily on prompt engineering.

### Cross-Lingual Retrieval Challenges

- Users may query in **English** while the corpus is primarily in **Tulu**.
- `all-MiniLM-L6-v2` provides basic multilingual embedding capability but is not optimized for Tulu specifically.
- Cross-encoder reranking partially compensates by jointly encoding query–passage pairs, improving relevance even across languages.

### Hallucination Mitigation

| Strategy | Implementation |
|----------|----------------|
| Strict prompt instructions | "Use ONLY provided passages" in `EN_PROMPT` and `TULU_PROMPT` |
| Unknown-answer phrase | English: *"I don't know"* · Tulu: *"ನನಗೆ ಗೊತ್ತಿಲ್ಲ"* |
| Source display | Raw retrieved passages shown to the user for verification |
| Low temperature | `temperature=0.2` reduces creative drift in generation |
| Two-stage retrieval | Reranking reduces irrelevant context reaching the LLM |

---

## Future Improvements

| Area | Improvement |
|------|-------------|
| **Embeddings** | Evaluate `LaBSE`, `multilingual-e5-large`, or Tulu-specific models for better cross-lingual retrieval |
| **Metadata-aware retrieval** | Filter or boost by `source`, `title`, or date before reranking |
| **Query routing** | Re-enable `classify_query()` to bypass RAG for conversational queries |
| **Self-correction fallback** | Detect "I don't know" answers and retry with general LLM knowledge |
| **Conversation memory** | Multi-turn chat with session history |
| **Evaluation pipeline** | RAGAS metrics, recall@K, MRR, human eval for Tulu fluency |
| **Larger corpus** | Expand with more news, folklore, academic texts, and parallel English–Tulu data |
| **Scalable index** | Replace `IndexFlatL2` with IVF or HNSW for larger corpora |
| **API layer** | Expose pipeline via FastAPI for programmatic access |
| **Source metadata in UI** | Show `[wiki] Article Title — chunk 3` instead of raw text only |

---

## Explaining This Project in Interviews

### 30-Second Elevator Pitch

> "I built TuluRAG — a retrieval-augmented generation system for Tulu, an endangered Dravidian language. Users ask questions through a Streamlit app; the system retrieves relevant passages from a curated Tulu corpus using FAISS vector search, reranks them with a cross-encoder, and generates grounded answers via Groq's Llama 3.1 — always showing the source passages."

### 2-Minute Technical Explanation

> "The core problem is that Tulu is a low-resource language — there's very little training data, so general LLMs hallucinate when asked about Tulu culture or grammar.
>
> My solution is a two-stage RAG pipeline. Offline, I ingest Tulu texts from Wikipedia, Bible translations, and web sources, chunk them with a sliding window, embed them with sentence-transformers, and store them in a FAISS index.
>
> At query time, the user's question is embedded with the same bi-encoder and FAISS returns the top 20 candidates. A cross-encoder then reranks those pairs jointly — which is slower but much more accurate — and the top 5 passages are injected into a strict grounding prompt. Groq's Llama 3.1 generates the final answer at low temperature, and the UI shows both the answer and the raw source passages.
>
> Key design decisions: I chose a two-stage retriever because bi-encoders are fast but imprecise, while cross-encoders are accurate but can't scale to the full corpus. I used Groq for sub-second LLM latency. The main open challenge is cross-lingual retrieval when users query in English against a Tulu corpus — I'm evaluating LaBSE as an upgrade path."

### Key Technical Highlights (for resume / portfolio)

- Built a **production-style RAG pipeline**: retrieve → rerank → generate
- Implemented **FAISS vector search** with sentence-transformer embeddings (384-dim)
- Applied **cross-encoder reranking** (MS MARCO) for precision improvement over bi-encoder alone
- Integrated **Groq API** (Llama 3.1 8B) for low-latency grounded generation
- Designed **multilingual prompt templates** for English, Tulu, and bilingual output
- Built an **offline data pipeline**: JSONL merge → embed → index
- Applied **hallucination mitigation** via strict grounding prompts and source citation UI
- Deployed an interactive **Streamlit** frontend with configurable pipeline parameters

### Likely Interview Questions

<details>
<summary><strong>Why RAG instead of fine-tuning?</strong></summary>

Low-resource language with limited labeled data. RAG lets us add/update the corpus without retraining, provides citeable sources, and is faster to iterate on.
</details>

<details>
<summary><strong>Why two-stage retrieval?</strong></summary>

Bi-encoder embeds query and documents independently — O(n) but fast. Cross-encoder jointly encodes pairs — accurate but O(k) per candidate. We retrieve 20 fast, rerank to 5 precisely.
</details>

<details>
<summary><strong>How do you prevent hallucination?</strong></summary>

Strict prompt ("use ONLY passages"), low temperature (0.2), unknown-answer fallback phrase, and source passages displayed to the user for verification.
</details>

<details>
<summary><strong>What would you improve next?</strong></summary>

Enable query routing, implement self-correction fallback, upgrade to LaBSE embeddings for better cross-lingual retrieval, and add a RAGAS evaluation pipeline.
</details>

---

## Contributing

Contributions are welcome! Here are some good starting points:

1. **Re-enable query classification** — uncomment `classify_query()` in `pipeline.py` and test routing accuracy
2. **Implement self-correction fallback** — detect "I don't know" responses and retry without context
3. **Add metadata to UI** — display `source`, `title`, and `url` in the sources panel
4. **Evaluate embedding models** — benchmark MiniLM vs LaBSE vs multilingual-e5 on Tulu retrieval
5. **Add evaluation scripts** — recall@K and answer faithfulness metrics
6. **Expand the corpus** — contribute new Tulu JSONL passages with proper `source` tags

### Development Setup

Follow the [Fresh Setup Guide](#fresh-setup-guide). When contributing new passages, commit changes to `passages.jsonl` or `bible_passages.jsonl` — not to generated files (`all_passages.jsonl`, `embeddings.npy`, `faiss_index.bin`).

Please open an issue before starting major changes.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License — free to use, modify, and distribute with attribution.
```

---

## Acknowledgements

- **[Tulu Wikipedia contributors](https://tcy.wikipedia.org/)** — primary corpus source for Tulu language content
- **[Hugging Face](https://huggingface.co/)** — `sentence-transformers`, `cross-encoder`, and `datasets` libraries
- **[Meta AI / FAISS team](https://github.com/facebookresearch/faiss)** — efficient vector similarity search
- **[Groq](https://groq.com/)** — fast LLM inference API
- **[Streamlit](https://streamlit.io/)** — interactive web UI framework
- **Wikimedia Foundation** — Tulu Wikipedia dataset (`wikimedia/wikipedia`, split `20231101.tcy`)

---

<p align="center">
  <sub>Built with ❤️ for endangered language preservation · Tulu (ತುಳು) · ISO 639-3: <code>tcy</code></sub>
</p>
