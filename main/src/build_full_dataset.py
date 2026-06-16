# src/build_full_dataset.py

import json
import os

# --- Paths ---
# Use absolute paths to avoid issues with where the script is run from
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data/processed")
OUTPUT_PATH = os.path.join(DATA_DIR, "all_passages.jsonl")

# --- Helper Function ---
def load_jsonl(path):
    # Safely loads a jsonl file, returns empty list if it doesn't exist
    if not os.path.exists(path):
        print(f"Warning: File not found, skipping: {path}")
        return []
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items

# --- Main Logic ---

# Create the output directory if it doesn't exist
os.makedirs(DATA_DIR, exist_ok=True)

# Load data from various sources
passages_path = os.path.join(DATA_DIR, "passages.jsonl")
bible_passages_path = os.path.join(DATA_DIR, "bible_passages.jsonl")

all_items = []
all_items.extend(load_jsonl(passages_path))
all_items.extend(load_jsonl(bible_passages_path))

if not all_items:
    print("Warning: No input data found. The output file will be empty.")
    print(f"Please ensure '{passages_path}' or '{bible_passages_path}' exist.")

# Write the combined output
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for item in all_items:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"\nCreated {OUTPUT_PATH} with {len(all_items)} total passages.")