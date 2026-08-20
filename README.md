# TuluRAG: Domain-Adaptive Dense Retrieval for Low-Resource Tulu

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: Sentence-Transformers](https://img.shields.io/badge/Framework-Sentence--Transformers-orange.svg)](https://www.sbert.net/)
[![Vector Index: FAISS](https://img.shields.io/badge/Index-FAISS-green.svg)](https://github.com/facebookresearch/faiss)

A domain-adaptive dense retrieval system and research benchmark for **Tulu (`tcy`)**, an under-resourced Dravidian language spoken by ~2 million people in coastal Karnataka and northern Kerala, India.

---

## 1. Overview

Retrieval-Augmented Generation (RAG) systems critically rely on the quality of their dense retrieval components. In high-resource languages, pretrained sentence transformers provide strong semantic search out of the box. However, for low-resource languages such as Tulu (written in the Kannada script, `Knda`), general-purpose encoders fail to adequately capture language-specific vocabulary, case markers, and morphological nuances.

This project investigates whether domain-adaptive contrastive fine-tuning on a curated set of Tulu query-passage pairs can align a pretrained multilingual embedding space to substantially improve dense retrieval for Tulu without inducing test data leakage.

---

## 2. Research Question

> **"Can domain-adaptive contrastive fine-tuning on a modest set of grounded Tulu query-passage pairs substantially improve dense retrieval performance over general-purpose encoders on an unseen Tulu retrieval benchmark?"**

---

## 3. Motivation & Baseline Setup

```text
Tulu (Low-Resource Language)
         ↓
Limited representation in generic pretrained encoders
         ↓
Weak dense retrieval performance
         ↓
Empirical Baseline Evaluation (A & B)
         ↓
Domain-Adaptive Contrastive Fine-Tuning (D)
```

To quantify this limitation, we evaluate three controlled configurations over a standardized **3,292-passage Tulu knowledge corpus** and a frozen test set of **90 human-annotated queries**:

### Experiment A: English Monolingual Baseline
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (6 layers, 384-d, 22.7M parameters).
- **Purpose**: Establish how an English-only pretrained encoder performs on the Tulu retrieval benchmark.
- **Finding**: Near-zero retrieval (**Recall@5 = 1.11%**, **Recall@20 = 3.33%**, **MRR@20 = 0.0071**). The model lacks subword vocabulary and script representations for Dravidian languages.

### Experiment B: Generic Multilingual Baseline
- **Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (12 layers, 384-d, 117.7M parameters).
- **Purpose**: Test whether simply using an off-the-shelf multilingual encoder is sufficient for Tulu retrieval.
- **Finding**: Substantially inadequate (**Recall@1 = 2.22%**, **Recall@5 = 3.33%**, **Recall@10 = 3.33%**, **Recall@20 = 3.33%**, **MRR@10 = 0.0250**). While covering Kannada script characters, general multilingual pretraining lacks exposure to Tulu-specific lexical terms and morphology.

### Experiment D: Tulu Domain-Adapted Encoder (Proposed)
- **Base**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Supervision**: 687 validated Tulu query-positive-passage pairs.
- **Objective**: `MultipleNegativesRankingLoss` with in-batch negatives.
- **Finding**: Experiment D improves Recall@5 from 3.33% to 37.78% (11.3× relative improvement) over the multilingual baseline on the frozen 90-query Tulu benchmark (**Recall@1 = 22.22%**, **Recall@5 = 37.78%**, **Recall@10 = 43.33%**, **Recall@20 = 52.22%**, **MRR@10 = 0.2802**).

---

## 4. Research & Methodology Workflow

```mermaid
flowchart TD
    A[Raw Tulu Corpus: 3,292 Passages] --> B[Document-Level Corpus Partition]
    B -->|61 Source Documents| C[Frozen Test Split: 90 Human Queries]
    B -->|548 Safe Documents| D[Candidate Passage Pool: 2,605 Passages]
    
    C --> E[Baseline A & B Evaluation]
    E --> F[Empirical Finding: Poor Baseline Retrieval\nRecall@5: 1.11% - 3.33%]
    
    D --> G[Synthetic Tulu Query-Passage Generation]
    G --> H[Morphological Validation & Grounding Filter]
    H --> I[Leakage Audit: 0 Query/Doc Collisions]
    I --> J[687 Validated Training Pairs]
    
    J --> K[Contrastive Fine-Tuning\nMultipleNegativesRankingLoss, 3 Epochs]
    K --> L[Experiment D Encoder: tulu_minilm_d/final]
    
    L --> M[Encode 3,292 Passages into FAISS IndexFlatIP]
    M --> N[Evaluate on 90 Frozen Queries]
    N --> O[Cross-Experiment Benchmark: A vs B vs D]
```

### Contrastive Learning Principle

For a given query $q$ and its grounded positive passage $p^+$:

$$\text{similarity}(q, p^+) > \text{similarity}(q, p_j^-) \quad \forall j \neq +$$

In-batch negatives serve as mutual distractors, pulling semantically matched Tulu queries and passages together while pushing unrelated passages apart in the 384-dimensional embedding space.

---

## 5. Strict Data Leakage Prevention

To ensure scientific validity, strict multi-tiered isolation was verified directly on the dataset files:

| Isolation Level | Description | Verification Metric |
| :--- | :--- | :---: |
| **Query-Level Isolation** | Training queries $\cap$ Evaluation queries | **0 collisions** |
| **Passage-Level Isolation** | Training passage IDs $\cap$ Evaluation passage IDs | **0 collisions** |
| **Document-Level Isolation** | Training source documents $\cap$ Evaluation source documents | **0 collisions** |

- **Frozen Test Benchmark**: 90 human-annotated queries referencing **61 source documents**.
- **Safe Training Pool**: 687 training pairs synthesized exclusively from the remaining **548 unexposed documents** (2,605 passages).

---

## 6. Experimental Results

Evaluated over the identical 3,292-passage corpus and 90 frozen evaluation queries:

| Metric | Experiment A<br>*(Monolingual MiniLM)* | Experiment B<br>*(Multilingual Base)* | **Experiment D**<br>*(Tulu-Adapted MiniLM)* |
| :--- | :---: | :---: | :---: |
| **Recall@1** | — | 2.22% (2/90) | **22.22% (20/90)** |
| **Recall@5** | 1.11% (1/90) | 3.33% (3/90) | **37.78% (34/90)** |
| **Recall@10** | — | 3.33% (3/90) | **43.33% (39/90)** |
| **Recall@20** | 3.33% (3/90) | 3.33% (3/90) | **52.22% (47/90)** |
| **MRR@5** | 0.0056 | 0.0250 | **0.2730** |
| **MRR@10** | — | 0.0250 | **0.2802** |
| **MRR@20** | 0.0071 | — | **0.2866** |
| **Median Latency** | 7.67 ms | 13.47 ms | **13.07 ms** |

### Diagnostic Checkpoint Progression

| Checkpoint Stage | Step | Train Loss | Recall@5 | Recall@20 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pre-FT Baseline** | 0 | — | 3.33% | 3.33% | 0.0250 |
| **Epoch 1** | 22 | 2.553 | 18.89% | 33.33% | 0.1182 |
| **Epoch 2** | 44 | 1.726 | 28.89% | 50.00% | 0.2352 |
| **Epoch 3 (Final)** | 66 | 0.959 | **37.78%** | **52.22%** | **0.2802** |

---

## 7. Scientific Interpretation

1. **Substantial Alignment Gain**: Recall@5 increases from **3.33%** with the generic multilingual baseline to **37.78%** after domain adaptation (+11.3× relative gain), and Recall@20 reaches **52.22%**.
2. **Top-1 Precision**: Top-1 retrieval jumps from 2.22% to 22.22% (10× improvement), while MRR@10 improves from 0.0250 to 0.2802.
3. **Retrieval is Not Solved**: While domain adaptation provides substantial improvement over the evaluated baselines, **more than half of the queries still fail to retrieve the gold passage within the top five**. This demonstrates significant headroom for future exploration.

---

## 8. Limitations

- **Evaluation Benchmark Scale**: The evaluation set is limited to 90 human-annotated queries across cultural, historical, and scriptural topics.
- **Synthetic Training Distribution**: Training queries were generated synthetically and may not capture all colloquial dialectal variations.
- **Single Architecture Evaluated**: Only one base encoder (`paraphrase-multilingual-MiniLM-L12-v2`) was fine-tuned.
- **Retrieval vs. Generation**: Retrieval evaluation does not automatically establish end-to-end RAG answer quality.
- **Corpus Scale**: The knowledge base contains 3,292 passages; expanding the corpus will require ongoing community data collection.

---

## 9. RAG Architecture vs. Research Contribution

### Research Contribution
The primary research contribution is the **Tulu domain-adapted dense retrieval model and zero-leakage benchmark**.

### Application Demonstration
An end-to-end RAG application is provided in `main/app/app.py` demonstrating the integration:

```text
User Query
    ↓
Tulu-Adapted MiniLM (models/tulu_minilm_d/final)
    ↓
FAISS IndexFlatIP Retrieval (indexes/experiment_d/faiss_index.bin)
    ↓
Cross-Encoder Reranking (optional)
    ↓
LLM Generator (Groq Llama-3)
    ↓
Grounded Tulu / English Answer
```

---

## 10. Quickstart & Reproducibility

### Installation

```bash
# Clone repository
git clone https://github.com/your-username/TuluRAG.git
cd TuluRAG

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables (optional, for Groq generation)
cp .env.example .env
```

### Option A: Run Retrieval & Application with Released Model

The repository includes the pre-indexed FAISS database and fine-tuned model weights:
- **Model**: `main/models/tulu_minilm_d/final/` (or via Hugging Face Hub)
- **FAISS Index**: `main/indexes/experiment_d/faiss_index.bin` (4.8 MB)
- **Passage Map**: `main/indexes/experiment_d/passage_ids.json` (136 KB)

> **Note on Model Distribution:** The 449 MB `model.safetensors` can be tracked via [Git LFS](https://git-lfs.github.com/) or downloaded directly from Hugging Face Hub. To load from Hugging Face Hub in Python:
> ```python
> from sentence_transformers import SentenceTransformer
> model = SentenceTransformer("dhrithikiran/tulu-retrieval-minilm")
> ```

```bash
# Run interactive Streamlit app
cd main
streamlit run app/app.py
```

### Option B: Reproduce Experiments from Scratch

```bash
cd main

# 1. Run Baseline A (Monolingual MiniLM)
python experiments/baselines/experiment_a/experiment_a_minilm.py

# 2. Run Baseline B (Generic Multilingual MiniLM)
python experiments/baselines/experiment_b/experiment_b_multilingual_minilm.py

# 3. Train Experiment D Encoder (3 epochs, MultipleNegativesRankingLoss)
python experiments/experiment_d/train_tulu_encoder.py

# 4. Run Full Evaluation & Cross-Experiment Comparison
python experiments/experiment_d/evaluate.py
```

---

## 11. Data Sources & Licensing

- **Code**: [MIT License](LICENSE)
- **Data Provenance & Model Licensing**: See [DATA_SOURCES.md](DATA_SOURCES.md) for full licensing details on Wikipedia, Bible, news corpora, and the base model Apache 2.0 license.

---

## 12. Citation & Course Context

Built as part of coursework for the **LLM Applications** elective (6th Semester).

**Collaborators:** Dhrithi, Diya, Bhanavi, Jo
