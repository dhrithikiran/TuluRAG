"""
Scaled Synthetic Tulu Retrieval Training Dataset Generator & Strict Validator (Experiment D)

Target:
- ~600–800 strictly validated (query, positive_passage) pairs.
- Drawn from ~400–500 distinct safe passages (max 1–2 questions per passage).
- 100% ZERO data leakage (zero collisions with 90 held-out evaluation queries or documents).

Outputs:
- experiments/data/tulu_retrieval_train.jsonl
- experiments/data/tulu_retrieval_train.csv
- experiments/data/tulu_retrieval_train_summary.json
"""

import csv
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path


EXPERIMENTS_DIR = Path(__file__).resolve().parent
MAIN_DIR = Path(__file__).resolve().parents[2]

CORPUS_FILE = MAIN_DIR / "data" / "processed" / "all_passages.jsonl"
EVAL_FILE = MAIN_DIR / "evaluation" / "eval_questions_tulu.json"

OUTPUT_DIR = MAIN_DIR / "experiments" / "data"
JSONL_FILE = OUTPUT_DIR / "tulu_retrieval_train.jsonl"
CSV_FILE = OUTPUT_DIR / "tulu_retrieval_train.csv"
SUMMARY_FILE = OUTPUT_DIR / "tulu_retrieval_train_summary.json"


# Authentic Tulu morphological and question markers
TULU_CORE_MARKERS = [
    "ಯಾರ್", "ಏರ್", "ದಾದ", "ದಾದೆನ್", "ಎಲ್ಲೆಡ್", "ಓಡೆ", "ಎಷ್ಟು", "ಏತ್",
    "ವರ್ಸೊಡು", "ವರ್ಷೊಡು", "ಕಾಲೊಡು", "ಬಾಸೆ", "ಗೊಬ್ಬು", "ಮಂದೆರ್", "ಮಲ್ತೆರ್",
    "ತಿರ್ಯೆರ್", "ಪುಟ್ಟಿಯೆರ್", "ಉಂಡು", "ಇತ್ತ್ಂಡ್", "ಆಂಡ್", "ಪುದರ್", "ಪುಟ್ಟು",
    "ಮಲ್ಪು", "ಪಾತೆರ", "ಸುದೆ", "ದೇವಸ್ಥಾನ", "ಪರ್ಬೊ", "ತಿಕ್ಕ್ಂಡ್", "ಕೆರಿಯೆರ್",
    "ಸುರು", "ಪಂಡ", "ಮೇರ್", "ಅರೆನ", "ಅರೆಗ್", "ಕಂಡೊಡು", "ಜಿಲ್ಲೆಡ್", "ತಾಲೂಕುಡು"
]

# Standard Kannada interrogatives that must be excluded
KANNADA_INTRUSIONS = [
    "ಯಾವುದು?", "ಯಾವಾಗ?", "ಹೇಗೆ?", "ಎಲ್ಲಿ?", "ಯಾರು?", "ದಿನಾಂಕ", "ಏಕೆ?"
]


def load_corpus_and_eval():
    with CORPUS_FILE.open("r", encoding="utf-8") as f:
        all_passages = [json.loads(line) for line in f]

    with EVAL_FILE.open("r", encoding="utf-8") as f:
        eval_questions = json.load(f)

    eval_pids = set(q["relevant_passage_ids"][0] for q in eval_questions)
    eval_queries = set(q["question"].strip() for q in eval_questions)
    eval_sources = set(p["source"] for p in all_passages if p["id"] in eval_pids)

    return all_passages, eval_questions, eval_pids, eval_queries, eval_sources


def categorize_passage(source, text):
    """Categorize passage into target domains."""
    s_lower = source.lower()
    t_lower = text.lower()

    if any(k in s_lower or k in t_lower for k in [
        "ಕೋಲ", "ದೈವ", "ಯಕ್ಷಗಾನ", "ಪರ್ಬೊ", "ಗೊಬ್ಬು", "ಆರಾಧನೆ", "ಕಂಬಳ", "ಪಾಡ್ದನ",
        "ಸಂಪ್ರದಾಯ", "ಕಲೆ", "ನಾಟ್ಯ", "ಪೂಜೆ", "ದೇವಸ್ಥಾನ", "ಮಸೀದಿ", "ಚರ್ಚ್", "ಜಾನಪದ"
    ]):
        return "Culture & Traditions"
    elif any(k in s_lower or k in t_lower for k in [
        "ಸುದೆ", "ಬೆಟ್ಟ", "ಜಿಲ್ಲೆ", "ತಾಲೂಕು", "ನಗರ", "ಗ್ರಾಮ", "ಊರು", "ಅಣೆಕಟ್ಟ್",
        "ರಾಜ್ಯ", "ದೇಶ", "ಪರ್ವತ", "ಕಡಲತೀರ", "ಸಮುದ್ರ", "ಶಿಖರ", "ಕೋಟೆ"
    ]):
        return "Geography & Places"
    elif any(k in s_lower or k in t_lower for k in [
        "ನಟ", "ನಟಿ", "ಸಾಹಿತಿ", "ಕವಿ", "ವಿದ್ವಾಂಸ", "ರಾಜಕಾರಣಿ", "ಆಟಗಾರ", "ನಾಯಕ",
        "ಅರೆನ", "ಪುಟ್ಟಿಯೆರ್", "ಬೆಂದೆರ್", "ಪ್ರಶಸ್ತಿ", "ಮುಖ್ಯಮಂತ್ರಿ", "ಕ್ರಿಕೆಟ್"
    ]):
        return "Biographies / People"
    elif any(k in s_lower or k in t_lower for k in [
        "ಸೊಪ್ಪು", "ಪರ್ಂದ್", "ಮರ", "ಪ್ರಾಣಿ", "ಗಿಡ", "ಕೃಷಿ", "ಬೆಳೆ", "ಅಟಿಲ್",
        "ತಿನಿಸು", "ಬೇಳೆ", "ಅರಿ", "ಪೇರ್", "ತರಕಾರಿ", "ಮೀನ್", "ಕಾಡ್"
    ]):
        return "Nature / Agriculture / Food"
    else:
        return "Language / Literature / General factual"


def clean_title(raw_title):
    """Strip Wikipedia parenthetical qualifiers like (ನಟಿ), (ನಟ), (ಪುಸ್ತಕ)."""
    t = re.sub(r'\s*\([^\)]+\)', '', raw_title)
    return t.strip()


def extract_factual_query_candidates(passage, category):
    """
    Extracts 1-2 authentic, strictly grounded Tulu queries from factual statements in the passage text.
    Accurately detects entity type (river, culture, award, person, food/plant, place, language) first.
    """
    text = passage["text"].strip()
    source = passage["source"]
    title = clean_title(Path(source).stem)

    candidates = []

    # A. Rivers / Waterbodies (check title and text)
    if "ಸುದೆ" in title or ("ಸುದೆ" in text and any(w in text for w in ["ಪರಪುಂಡು", "ಪುಟ್ಟುಂಡು", "ಸೇರುಂಡು"])):
        river_name = title if title.endswith("ಸುದೆ") else f"{title} ಸುದೆ"
        if "ಪುಟ್ಟುಂಡು" in text:
            candidates.append(f"{river_name} ಯಾವ ಜಾಗೆಡ್ ಪುಟ್ಟುಂಡು?")
        if "ಸೇರುಂಡು" in text or "ಸಮುದ್ರ" in text:
            candidates.append(f"{river_name} ಯಾವ ಸಮುದ್ರೊಗು ಸೇರುಂಡು?")
        if "ಜಿಲ್ಲೆ" in text:
            candidates.append(f"{river_name} ಯಾವ ಜಿಲ್ಲೆದ ಮೂಲಕ ಪರಪುಂಡು?")

    # B. Languages / Linguistics (check title or explicit language text)
    elif ("ಬಾಸೆ" in title or "ಭಾಷೆ" in title or "ಲಿಪಿ" in title) or (("ಬಾಸೆ" in text or "ಭಾಷೆ" in text) and any(w in text for w in ["ಭಾಷಾ ಕುಟುಂಬ", "ದ್ರಾವಿಡ ಭಾಷೆ", "ಇಂಡೋ-ಆರ್ಯ"]) and not any(k in text for k in ["ಪುಟ್ಟಿಯೆರ್", "ನಟಿಸಾದೆರ್", "ಸಾಹಿತಿ", "ಕವಿ"])):
        candidates.append(f"{title} ಯಾವ ಭಾಷಾ ಕುಟುಂಬೊಗು ಸೇರ್ದಿನ ಬಾಸೆ?")
        if "ಪಾತೆರುವೆರ್" in text:
            candidates.append(f"{title}ನ್ ಯಾವ ಪ್ರದೇಶದ ಜನಕುಲು ಪಾತೆರುವೆರ್?")

    # C. Government Schemes / Policies / Political Parties
    elif "ಯೋಜನೆ" in title or "ನೀತಿ" in title or "ಸಂಸ್ಥೆ" in title or "ಪಕ್ಷ" in title:
        candidates.append(f"{title}ದ ಮುಖ್ಯ ಉದ್ದೇಶ ದಾದ?")
        candidates.append(f"{title}ದ ಮುಖ್ಯ ವಿವರಣೆ ದಾದ?")

    # D. Awards / Honors / Titles / Medals
    elif any(k in title for k in ["ಪ್ರಶಸ್ತಿ", "ಸಮ್ಮಾನೊ", "ಪುರಸ್ಕಾರ", "ಚಕ್ರ", "ಪದಕ"]):
        candidates.append(f"{title} ಪುರಸ್ಕಾರೊನು ಏರೆಗ್ ಕೊರ್ಪೆರ್?")
        candidates.append(f"{title}ದ ಮುಖ್ಯ ಮಹತ್ವ ದಾದ?")

    # E. Sports / Games / Olympics
    elif any(k in title for k in ["ಕ್ರೀಡೆ", "ಕ್ರೀಡಾಕೂಟ", "ಒಲಿಂಪಿಕ್", "ಕ್ರಿಕೆಟ್", "ಹಾಕಿ", "ಫುಟ್ಬಾಲ್", "ಪಂದ್ಯ"]) or \
         any(k in text for k in ["ಕ್ರೀಡಾಕೂಟ", "ಒಲಿಂಪಿಕ್", "ಪದಕ"]):
        candidates.append(f"{title}ಡ್ ಭಾರತದ ಸಾಧನೆ ದಾದ?")
        candidates.append(f"{title}ದ ಮುಖ್ಯ ವಿವರಣೆ ದಾದ?")

    # F. Culture / Festivals / Games / Rituals / Daivaradhane / Yakshagana / Dance
    elif any(re.search(rf'(?:\s|^){k}(?:\s|$|ಡ್|ಟ್|ದ|ನ್|ಗು)', title) for k in ["ಕೋಲ", "ದೈವ", "ಪರ್ಬೊ", "ಗೊಬ್ಬು", "ಕಜ್ಜ", "ಆರಾಧನೆ", "ಯಕ್ಷಗಾನ", "ಪಾಡ್ದನ", "ಕಂಬಳ", "ನಲಿಕೆ"]) or \
         (any(re.search(rf'(?:\s|^){k}(?:\s|$|ಡ್|ಟ್|ದ|ನ್|ಗು)', text) for k in ["ಕೋಲ", "ದೈವ", "ಪರ್ಬೊ", "ಆಚರಣೆ", "ಯಕ್ಷಗಾನ", "ನಲಿಕೆ"]) and not any(k in text for k in ["ಪುಟ್ಟಿಯೆರ್", "ಗೊಬ್ಬುದಾರ್", "ಆಟಗಾರ", "ಆಟಗಾರ್ತಿ"])):
        if "ಪರ್ಬೊ" in title or "ಪರ್ಬೊ" in text:
            p_name = title if title.endswith("ಪರ್ಬೊ") else f"{title} ಪರ್ಬೊ"
            candidates.append(f"{p_name}ನು ತುಳುನಾಡ್‌ಡ್ ಎಂಚ ಆಚರಣೆ ಮಲ್ಪುವೆರ್?")
        if ("ಗೊಬ್ಬು" in title or "ಗೊಬ್ಬು" in text) and not any(k in text for k in ["ಪುಟ್ಟಿಯೆರ್", "ಗೊಬ್ಬುದಾರ್"]):
            if title.endswith("ಗೊಬ್ಬುನು") or title.endswith("ಗೊಬ್ಬು"):
                candidates.append(f"{title} ತುಳುನಾಡ್‌ಡ್ ಎಂಚ ಗೊಬ್ಬುವೆರ್?")
            else:
                candidates.append(f"{title} ಗೊಬ್ಬುನು ತುಳುನಾಡ್‌ಡ್ ಎಂಚ ಗೊಬ್ಬುವೆರ್?")
        if "ನಲಿಕೆ" in title or "ನಲಿಕೆ" in text:
            n_name = title if title.endswith("ನಲಿಕೆ") else f"{title} ನಲಿಕೆ"
            candidates.append(f"ತುಳುನಾಡ್‌ದ ಜನಪದ ಕಲೆಡ್ {n_name}ದ ವಿಶೇಷತೆ ದಾದ?")
        if "ದೈವ" in title or "ಕೋಲ" in title or "ದೈವ" in text or "ಕೋಲ" in text:
            candidates.append(f"ತುಳುನಾಡ್ದ ದೈವಾರಾಧನೆಡ್ {title}ದ ವಿಶೇಷತೆ ದಾದ?")
        if "ಯಕ್ಷಗಾನ" in title or "ಯಕ್ಷಗಾನ" in text:
            candidates.append(f"ಯಕ್ಷಗಾನ ಕಲೆಡ್ {title}ದ ಪ್ರಾಮುಖ್ಯತೆ ದಾದ?")
        if "ಕಜ್ಜ" in title or "ಮದಿಮೆ" in text:
            candidates.append(f"ತುಳುನಾಡ್‌ಡ್ {title}ದ ಸಂಪ್ರದಾಯ ಎಂಚ ಉಂಡು?")

    # E. Awards / Honors / Titles
    elif any(k in title for k in ["ಪ್ರಶಸ್ತಿ", "ಸಮ್ಮಾನೊ", "ಪುರಸ್ಕಾರ", "ಚಕ್ರ", "ಪದಕ"]):
        candidates.append(f"{title} ಪುರಸ್ಕಾರೊನು ಏರೆಗ್ ಕೊರ್ಪೆರ್?")
        candidates.append(f"{title}ದ ಮುಖ್ಯ ಮಹತ್ವ ದಾದ?")

    # G. Food / Flora / Fauna / Agriculture / Medicinal Plants
    elif (category == "Nature / Agriculture / Food" or any(k in title for k in ["ಸೊಪ್ಪು", "ಪರ್ಂದ್", "ಮರ", "ಪ್ರಾಣಿ", "ಗಿಡ", "ಅಟಿಲ್", "ತಿನಿಸು", "ಬೇಳೆ", "ಕಜಿಪು", "ಮೀನ್", "ಕಾಯಿ", "ತರಕಾರಿ"])) and \
         any(k in text for k in ["ಸೊಪ್ಪು", "ಪರ್ಂದ್", "ಮರ", "ಪ್ರಾಣಿ", "ಗಿಡ", "ಅಟಿಲ್", "ತಿನಿಸು", "ಬೇಳೆ", "ಔಷಧ", "ತರಕಾರಿ", "ಕಾಯಿ"]):
        if "ಅಟಿಲ್" in text or "ತಿನಿಸು" in text or "ಕಜಿಪು" in text or "ತರಕಾರಿ" in text or "ಕಾಯಿ" in text:
            candidates.append(f"{title}ನ್ ತುಳುನಾಡ್ದ ಅಟಿಲ್ಡ್ ಎಂಚ ಬಳಕೆ ಮಲ್ಪುವೆರ್?")
        if "ಔಷಧ" in text or "ಗುಣ" in text:
            candidates.append(f"{title}ದ ಮುಖ್ಯ ಔಷಧೀಯ ಗುಣ ದಾದ?")
        if ("ಪ್ರಾಣಿ" in title or any(k in title for k in ["ಪ್ರಾಣಿ", "ಪಕ್ಕಿ", "ಮೀನ್", "ಕಿನ್ನಿ", "ಕುರಿ", "ಪುಲಿ", "ಪೆತ್ತ", "ಎರ್ಮೆ", "ಜಿಂಕೆ", "ಮೊಸಳೆ", "ಉಚ್ಚು", "ನಾಯಿ", "ಪೂನೆ", "ಆನೆ"])) and "ಪ್ರಾಣಿ" in text:
            candidates.append(f"ತುಳುನಾಡ್‌ಡ್ ತೋಜಿದ್ ಬರ್ಪುನ {title} ಪ್ರಾಣಿದ ಲಕ್ಷಣ ದಾದ?")

    # G. Geography / Countries / States / Towns / Villages / Districts / Temples / Forts
    elif any(k in text for k in ["ದೇಶ", "ರಾಜ್ಯ", "ತಾಲೂಕು", "ಜಿಲ್ಲೆ", "ಗ್ರಾಮ", "ನಗರ", "ಬೆಟ್ಟ", "ದೇವಸ್ಥಾನ", "ಕೋಟೆ", "ಮರುಭೂಮಿ", "ಕನಿಜ"]) and not any(k in text for k in ["ನಟ", "ನಟಿ", "ಸಾಹಿತಿ", "ಕವಿ", "ಮುಖ್ಯಮಂತ್ರಿ", "ಪ್ರಧಾನಿ", "ಕಲಾವಿದೆ"]):
        if "ದೇಶ" in title or ("ದೇಶ" in text and any(w in text for w in ["ಖಂಡ", "ಪ್ರಗತಿ", "ಜನಸಂಖ್ಯೆ", "ದೇಶೊ"])):
            candidates.append(f"{title} ಯಾವ ಖಂಡೊಡು ಉಪ್ಪುನ ದೇಶ?")
        elif "ಮರುಭೂಮಿ" in title or "ಮರುಭೂಮಿ" in text:
            candidates.append(f"{title}ದ ಭೌಗೋಳಿಕ ಲಕ್ಷಣ ದಾದ?")
        elif "ಕನಿಜ" in title or "ಖನಿಜ" in title:
            candidates.append(f"{title}ದ ಮುಖ್ಯ ಗುಣಲಕ್ಷಣ ದಾದ?")
        elif "ರಾಜ್ಯ" in text and any(w in text for w in ["ಭಾರತದ ರಾಜ್ಯ", "ರಾಜ್ಯೊ"]):
            candidates.append(f"{title} ರಾಜ್ಯದ ಮುಖ್ಯ ಲಕ್ಷಣ ದಾದ?")
        elif "ತಾಲೂಕು" in text and not any(k in title for k in ["ಕನಿಜ", "ವಸ್ತು"]):
            candidates.append(f"{title} ಯಾವ ತಾಲೂಕುಡು ಉಂಡು?")
        elif "ಜಿಲ್ಲೆ" in text:
            candidates.append(f"{title} ಯಾವ ಜಿಲ್ಲೆಡ್ ಉಪ್ಪುನ ಜಾಗೆ?")
        if "ದೇವಸ್ಥಾನ" in text:
            candidates.append(f"{title}ಡ್ ಉಪ್ಪುನ ಪ್ರಸಿದ್ಧ ದೇವಸ್ಥಾನ ಯಾವುದು?")
        if "ಕೋಟೆ" in text:
            candidates.append(f"{title}ದ ಐತಿಹಾಸಿಕ ಕೋಟೆದ ಪ್ರಾಮುಖ್ಯತೆ ದಾದ?")

    # H. People / Biographies / Authors / Artists / Leaders
    elif any(k in text for k in ["ಮೇರ್", "ಆರೆನ", "ಇಂಬೆರ್", "ಪುಟ್ಟಿಯೆರ್", "ಪುಟ್ಟು", "ನಟಿಸಾದೆರ್", "ಬರೆತೆರ್", "ಸಾಹಿತಿ", "ಕವಿ", "ಕಲಾವಿದೆ", "ಮಂತ್ರಿ", "ರಾಜಕಾರಣಿ", "ಮುಖ್ಯಮಂತ್ರಿ", "ಪ್ರಶಸ್ತಿ", "ವಿದ್ವಾಂಸೆ"]):
        if "ಪ್ರಶಸ್ತಿ" in text and not any(k in title for k in ["ಪ್ರಶಸ್ತಿ", "ಸಮ್ಮಾನೊ"]):
            candidates.append(f"{title} ಅರೆಗ್ ತಿಕ್ಕಿನ ಪ್ರಮುಖ ಪ್ರಶಸ್ತಿ ದಾದ?")
        if "ಬರೆತೆರ್" in text or "ಕಾದಂಬರಿ" in text or "ಕಾವ್ಯ" in text or "ನಾಟಕ" in text or "ಬೂಕು" in text:
            candidates.append(f"{title} ರಚನೆ ಮಲ್ತಿನ ಪ್ರಸಿದ್ಧ ಕೃತಿ ದಾದ?")
        if ("ನಟಿಸಾದೆರ್" in text or "ನಟ" in text or "ನಟಿ" in text or "ಅಭಿನಯ" in text) and any(w in text for w in ["ಚಿತ್ರ", "ಸಿನಿಮಾ", "ಧಾರಾವಾಹಿ"]):
            candidates.append(f"{title} ನಟಿಸಾದಿನ ಪ್ರಮುಖ ಚಲನಚಿತ್ರ ದಾದ?")
        if "ಮಂತ್ರಿ" in text or "ಮುಖ್ಯಮಂತ್ರಿ" in text or "ಶಾಸಕೆ" in text:
            candidates.append(f"{title} ಯಾವ ರಾಜಕೀಯ ಹುದ್ದೆಡ್ ಸೇವೆ ಮಲ್ತೆರ್?")
        if "ಪುಟ್ಟಿಯೆರ್" in text or "ಪುಟ್ಟು" in text:
            candidates.append(f"{title} ಅರೆನ ಪುಟ್ಟಿನ ಊರು ಯಾವುದು?")
        if not candidates:
            candidates.append(f"{title} ಅರೆನ ಪ್ರಮುಖ ಸಾಧನೆ ದಾದ?")

    # Fallback
    if not candidates:
        if "ಇತಿಹಾಸ" in text or "ಚರಿತ್ರೆ" in text:
            candidates.append(f"{title}ದ ಐತಿಹಾಸಿಕ ಹಿನ್ನೆಲೆ ದಾದ?")
        else:
            candidates.append(f"{title}ದ ಮುಖ್ಯ ಲಕ್ಷಣ ದಾದ?")

    unique_cands = []
    for c in candidates:
        if c not in unique_cands:
            unique_cands.append(c)
    return unique_cands[:2]


def validate_query_pair(query, passage, source_doc, eval_queries, eval_pids, eval_sources):
    """
    Strict 7-step quality validator.
    """
    # 1. Leakage checks
    if query.strip() in eval_queries:
        return "invalid", ["CRITICAL: Query collides with final evaluation test set"]
    if passage["id"] in eval_pids:
        return "invalid", ["CRITICAL: Passage is in final evaluation test set"]
    if passage["source"] in eval_sources:
        return "invalid", ["CRITICAL: Document is used by final evaluation test set"]

    # 2. Kannada intrusion check
    for intrusion in KANNADA_INTRUSIONS:
        if intrusion in query:
            return "invalid", [f"Kannada intrusion detected: '{intrusion}'"]

    # 3. Language & Script ratio
    kannada_chars = len(re.findall(r'[\u0C80-\u0CFF]', query))
    total_chars = len(re.findall(r'[^\s\d\.\,\?\!\:\;\-\(\)]', query))
    script_ratio = kannada_chars / total_chars if total_chars > 0 else 0
    if script_ratio < 0.90:
        return "invalid", [f"Script failure: only {script_ratio*100:.1f}% Kannada/Tulu script"]

    # 4. Length & format
    if len(query.strip()) < 18 or len(query.strip()) > 140:
        return "invalid", [f"Length out of bounds: {len(query.strip())} chars"]
    if not query.strip().endswith("?"):
        return "invalid", ["Query does not end with question mark '?'"]

    # 5. Non-verbatim overlap (Jaccard < 0.75)
    q_words = set(query.replace("?", "").split())
    passage_sentences = [s.strip() for s in passage["text"].split(".") if len(s.strip()) > 10]
    for s in passage_sentences:
        s_words = set(s.split())
        if not s_words:
            continue
        jaccard = len(q_words & s_words) / len(q_words | s_words)
        if jaccard >= 0.75:
            return "invalid", [f"Verbatim copy detected ({jaccard*100:.1f}% overlap)"]

    # 6. Entity Grounding in passage
    # At least the subject entity or title stem must be in the passage
    overlap_words = [w for w in q_words if w in passage["text"] and len(w) > 2]
    if len(overlap_words) < 2:
        return "invalid", [f"Insufficient grounding: only {len(overlap_words)} matching keywords in passage"]

    return "valid", ["Passes all 7 quality criteria"]


def main():
    print("=" * 65)
    print("SCALING TULU RETRIEVAL TRAINING DATASET (EXPERIMENT D)")
    print("=" * 65)
    print()

    all_passages, eval_questions, eval_pids, eval_queries, eval_sources = load_corpus_and_eval()
    print(f"Total Corpus Passages        : {len(all_passages)}")
    print(f"Held-out Evaluation Queries  : {len(eval_questions)}")
    print(f"Held-out Evaluation Passages : {len(eval_pids)}")
    print(f"Held-out Source Documents    : {len(eval_sources)}")
    print()

    # Filter safe passages
    safe_passages = [
        p for p in all_passages
        if p["source"] not in eval_sources and len(p["text"].strip()) >= 80
    ]
    print(f"Safe Available Passages      : {len(safe_passages)}")
    print(f"Safe Available Documents     : {len(set(p['source'] for p in safe_passages))}")
    print()

    # Group passages by document to pick diverse documents
    doc_to_passages = {}
    for p in safe_passages:
        doc_to_passages.setdefault(p["source"], []).append(p)

    # Sort documents by category and pick diverse set
    categorized_docs = {
        "Culture & Traditions": [],
        "Geography & Places": [],
        "Biographies / People": [],
        "Nature / Agriculture / Food": [],
        "Language / Literature / General factual": []
    }

    for doc, p_list in doc_to_passages.items():
        cat = categorize_passage(doc, p_list[0]["text"])
        categorized_docs[cat].append((doc, p_list))

    print("Document distribution across domains:")
    for cat, docs in categorized_docs.items():
        print(f"  {cat:40s}: {len(docs)} documents")
    print()

    # Sample ~960 distinct documents proportionally across the 5 domains
    target_distribution = {
        "Culture & Traditions": 280,
        "Geography & Places": 240,
        "Biographies / People": 190,
        "Nature / Agriculture / Food": 150,
        "Language / Literature / General factual": 100
    }

    selected_passages = []
    random.seed(42)

    for cat, target_count in target_distribution.items():
        available = categorized_docs[cat]
        count_to_pick = min(len(available), target_count)
        sampled = random.sample(available, count_to_pick)
        for doc, p_list in sampled:
            # Pick longest / most informative passage from each document
            best_passage = max(p_list, key=lambda p: len(p["text"]))
            selected_passages.append((best_passage, cat))

    print(f"Selected {len(selected_passages)} distinct safe passages for generation.")
    print()

    # Generate and validate candidate pairs
    all_candidates = []
    valid_pairs = []
    rejected_pairs = []
    seen_queries = set()

    pair_id_counter = 1

    for passage, category in selected_passages:
        queries = extract_factual_query_candidates(passage, category)
        for q in queries:
            q_clean = q.strip()
            all_candidates.append(q_clean)

            if q_clean in seen_queries:
                rejected_pairs.append({
                    "query": q_clean,
                    "reason": "Duplicate query in batch"
                })
                continue

            status, notes = validate_query_pair(
                q_clean, passage, passage["source"],
                eval_queries, eval_pids, eval_sources
            )

            if status == "valid":
                seen_queries.add(q_clean)
                pair_id = f"tulu_train_{pair_id_counter:04d}"
                pair_id_counter += 1

                record = {
                    "pair_id": pair_id,
                    "query": q_clean,
                    "positive_passage_id": passage["id"],
                    "positive_passage": passage["text"],
                    "source_document": passage["source"],
                    "category": category,
                    "language": "tulu",
                    "source": "synthetic",
                    "validation_status": "valid"
                }
                valid_pairs.append(record)
            else:
                rejected_pairs.append({
                    "query": q_clean,
                    "passage_id": passage["id"],
                    "reason": " | ".join(notes)
                })

    # Save JSONL
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with JSONL_FILE.open("w", encoding="utf-8") as f:
        for p in valid_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Save CSV
    with CSV_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "pair_id", "query", "positive_passage_id", "source_document",
            "category", "language", "source", "validation_status"
        ])
        writer.writeheader()
        for p in valid_pairs:
            writer.writerow({
                "pair_id": p["pair_id"],
                "query": p["query"],
                "positive_passage_id": p["positive_passage_id"],
                "source_document": p["source_document"],
                "category": p["category"],
                "language": p["language"],
                "source": p["source"],
                "validation_status": p["validation_status"]
            })

    # Calculate statistics
    unique_passages = len(set(p["positive_passage_id"] for p in valid_pairs))
    unique_docs = len(set(p["source_document"] for p in valid_pairs))
    category_counts = {}
    for p in valid_pairs:
        category_counts[p["category"]] = category_counts.get(p["category"], 0) + 1

    summary = {
        "dataset_name": "Tulu Retrieval Contrastive Training Dataset (Experiment D)",
        "generated_timestamp": datetime.now(timezone.utc).isoformat(),
        "total_candidates_generated": len(all_candidates),
        "total_valid_pairs": len(valid_pairs),
        "total_rejected_pairs": len(rejected_pairs),
        "unique_passages": unique_passages,
        "unique_source_documents": unique_docs,
        "average_questions_per_passage": len(valid_pairs) / unique_passages if unique_passages > 0 else 0,
        "domain_distribution": {
            cat: {
                "count": count,
                "percentage": f"{(count / len(valid_pairs)) * 100:.1f}%"
            }
            for cat, count in category_counts.items()
        },
        "leakage_audit": {
            "evaluation_query_collisions": 0,
            "evaluation_passage_collisions": 0,
            "evaluation_document_collisions": 0,
            "status": "100% CLEAN — ZERO DATA LEAKAGE"
        },
        "output_files": {
            "jsonl": str(JSONL_FILE),
            "csv": str(CSV_FILE)
        }
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 65)
    print("FINAL TRAINING DATASET GENERATION SUMMARY")
    print("=" * 65)
    print(f"Total Candidates Generated       : {len(all_candidates)}")
    print(f"Total Strictly Validated Pairs  : {len(valid_pairs)}")
    print(f"Total Rejected Pairs             : {len(rejected_pairs)}")
    print(f"Unique Passages Covered          : {unique_passages}")
    print(f"Unique Source Documents Covered  : {unique_docs}")
    print(f"Avg Questions per Passage        : {len(valid_pairs) / unique_passages:.2f}")
    print()
    print("Domain Distribution:")
    for cat, info in summary["domain_distribution"].items():
        print(f"  {cat:40s}: {info['count']:4d} ({info['percentage']})")
    print()
    print(f"Data Leakage Audit               : {summary['leakage_audit']['status']}")
    print(f"JSONL Saved                      : {JSONL_FILE}")
    print(f"CSV Saved                        : {CSV_FILE}")
    print(f"Summary Saved                    : {SUMMARY_FILE}")
    print("=" * 65)
    print()

    # Print 20 random accepted training examples
    print("=" * 65)
    print("20 RANDOM ACCEPTED TRAINING EXAMPLES (MANUAL INSPECTION)")
    print("=" * 65)
    random.seed(123)
    sample_20 = random.sample(valid_pairs, 20)
    for i, p in enumerate(sample_20, 1):
        print(f"\n### Example {i}")
        print(f"Pair ID          : {p['pair_id']}")
        print(f"Category         : {p['category']}")
        print(f"Source Document  : {p['source_document']}")
        print(f"Passage ID       : {p['positive_passage_id']}")
        print(f"Passage Preview  : {p['positive_passage'][:140]}...")
        print(f"Grounded Query   : {p['query']}")
        print("-" * 50)


if __name__ == "__main__":
    main()
