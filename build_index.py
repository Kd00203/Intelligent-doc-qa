"""
Build FAISS index from documents in the data/ directory.
Run: python pipeline/build_index.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pipeline.ingest     import ingest_directory
from pipeline.vectorstore import build_index, save_index

DATA_DIR = "data/documents"

if __name__ == "__main__":
    print(f"Ingesting documents from: {DATA_DIR}")
    chunks = ingest_directory(DATA_DIR)

    if not chunks:
        print("No chunks to index. Add documents to data/documents/ and retry.")
        sys.exit(1)

    print("\nBuilding FAISS index...")
    index = build_index(chunks)
    save_index(index, chunks)

    print("\n✅ Index ready. You can now run the API or CLI.")
