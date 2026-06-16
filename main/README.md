# TuluRAG Application

> Full project documentation lives in the **[repository root README](../README.md)**.

## Quick Start

```bash
cd main/
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your GROQ_API_KEY

# Raw datasets (passages.jsonl, bible_passages.jsonl) are included in the repo.
# Generate indexing artifacts locally:
python src/build_full_dataset.py   # → all_passages.jsonl
python src/embed_index.py          # → embeddings.npy, faiss_index.bin

streamlit run app/app.py           # → http://localhost:8501
```

See the [root README](../README.md) for repository contents, data preparation, and interview guide.
