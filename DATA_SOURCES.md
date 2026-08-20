# Data Provenance & Licensing Information

This document outlines the data sources, provenance, extraction methods, usage, redistribution rights, and licensing terms for the corpora, evaluation benchmarks, and models used in **TuluRAG: Domain-Adaptive Dense Retrieval for Low-Resource Tulu**.

---

## 1. Corpus Sources & Licensing

The canonical knowledge corpus consists of **3,292 text passages** partitioned from the following sources:

| Source Domain | Document Count | Passage Count | License / Terms | Primary URL / Source | Extraction Method | Redistribution Rights | Attribution Requirements |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **Tulu Wikipedia (`tcy`)** | ~420 | 2,130 | [CC BY-SA 3.0 / 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | [tcy.wikipedia.org](https://tcy.wikipedia.org/) | Wikipedia API / Trafilatura text extraction | ShareAlike redistribution permitted | Attribute Wikimedia contributors |
| **Tulu Historical Scripture** | ~110 | 850 | Public Domain / Educational Research | Historical Missionary Texts (Basel Mission, 1840s–1900s) | OCR / Digital archival transcription | Non-commercial educational research | Basel Mission archives |
| **Tulu News & Cultural Articles** | ~79 | 312 | Non-commercial Academic Research / Fair Use | Coastal Karnataka cultural & literary archives | Web scraping & manual text curation | Research benchmark distribution only | Credit original cultural publications |

---

## 2. Evaluation Benchmark (Frozen Test Set)

- **File**: `main/evaluation/eval_questions_tulu.json`
- **Size**: 90 questions paired with ground-truth relevant passage IDs.
- **Provenance**: Authored and validated by native Tulu speakers and linguists.
- **Usage**: Evaluation benchmark for dense retrieval models on low-resource Tulu.
- **License**: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Redistribution Rights**: Fully open for academic and research benchmarking with attribution.

---

## 3. Synthetic Training Dataset (Experiment D)

- **File**: `main/experiments/data/tulu_retrieval_train.jsonl`
- **Size**: 687 query-positive passage pairs.
- **Provenance**: Synthesized exclusively from 548 safe training documents (with strict document-level exclusion of all 61 evaluation source documents).
- **Usage**: Contrastive fine-tuning of sentence encoders.
- **License**: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Redistribution Rights**: Fully open for non-commercial research and academic reproduction.

---

## 4. Pretrained Base Model & Fine-Tuned Derivatives

- **Base Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  - **Base License**: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
  - **Authors**: Nils Reimers, Iryna Gurevych (Sentence-Transformers)
- **Fine-Tuned Weights (`main/models/tulu_minilm_d/final`)**:
  - Fine-tuned derivative under the Apache 2.0 license for academic, educational, and research use.

---

## 5. Software License

All original Python source code in this repository is licensed under the [MIT License](LICENSE).
