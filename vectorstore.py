"""
Intelligent Document Q&A — Embedding & FAISS Vector Store
Author: Kalyani Deshmane
"""

import os
import json
import pickle
from typing import List, Tuple

import faiss
import numpy as np
from openai import OpenAI

from pipeline.ingest import Chunk

# ── Config ─────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "text-embedding-3-small"
EMBED_DIM       = 1536      # text-embedding-3-small output dim
INDEX_PATH      = "data/faiss.index"
CHUNKS_PATH     = "data/chunks.pkl"
BATCH_SIZE      = 100       # OpenAI embedding batch size

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Embedding ───────────────────────────────────────────────────────────────────
def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of texts using OpenAI API in batches."""
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_vecs = [item.embedding for item in response.data]
        all_embeddings.extend(batch_vecs)
        print(f"  Embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)} texts")
    return np.array(all_embeddings, dtype=np.float32)


# ── FAISS Index ─────────────────────────────────────────────────────────────────
def build_index(chunks: List[Chunk]) -> faiss.IndexFlatIP:
    """Build a FAISS inner-product (cosine) index from chunks."""
    texts = [c.text for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    vectors = embed_texts(texts)

    # L2-normalise for cosine similarity via inner product
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vectors)
    print(f"FAISS index built with {index.ntotal} vectors.")
    return index


def save_index(index: faiss.IndexFlatIP, chunks: List[Chunk]):
    os.makedirs("data", exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"Index saved to {INDEX_PATH}")
    print(f"Chunks saved to {CHUNKS_PATH}")


def load_index() -> Tuple[faiss.IndexFlatIP, List[Chunk]]:
    if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            "Vector store not found. Run `python pipeline/build_index.py` first."
        )
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    print(f"Loaded index with {index.ntotal} vectors and {len(chunks)} chunks.")
    return index, chunks


# ── Retrieval ───────────────────────────────────────────────────────────────────
def retrieve(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: List[Chunk],
    top_k: int = 5,
) -> List[Tuple[Chunk, float]]:
    """Return top-k most relevant chunks for a query."""
    query_vec = np.array(embed_texts([query]), dtype=np.float32)
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append((chunks[idx], float(score)))
    return results
