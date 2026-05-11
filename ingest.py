"""
Intelligent Document Q&A — Document Ingestion & Chunking
Author: Kalyani Deshmane
"""

import os
import hashlib
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, field

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)


# ── Data Model ─────────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    chunk_id:    str
    doc_id:      str
    source:      str         # file name
    page:        int
    text:        str
    metadata:    Dict = field(default_factory=dict)


# ── Loader Registry ─────────────────────────────────────────────────────────────
LOADERS = {
    ".pdf":  PyPDFLoader,
    ".txt":  TextLoader,
    ".docx": Docx2txtLoader,
    ".md":   UnstructuredMarkdownLoader,
}

# ── Chunking Config ─────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 80


def load_document(file_path: str):
    """Load a document using the appropriate LangChain loader."""
    ext = Path(file_path).suffix.lower()
    loader_cls = LOADERS.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {list(LOADERS)}")
    return loader_cls(file_path).load()


def chunk_documents(docs, chunk_size: int = CHUNK_SIZE,
                    chunk_overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Split LangChain documents into Chunk objects."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Chunk] = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", 0)
        splits = splitter.split_text(doc.page_content)

        for i, text in enumerate(splits):
            doc_id   = hashlib.md5(source.encode()).hexdigest()[:8]
            chunk_id = f"{doc_id}_p{page}_c{i}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source=source,
                page=page,
                text=text.strip(),
                metadata={"chunk_index": i, **doc.metadata},
            ))
    return chunks


def ingest_directory(data_dir: str) -> List[Chunk]:
    """Recursively ingest all supported documents from a directory."""
    all_chunks: List[Chunk] = []
    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = [f for ext in LOADERS for f in data_path.rglob(f"*{ext}")]
    if not files:
        print(f"No supported documents found in {data_dir}")
        return []

    print(f"Found {len(files)} file(s) to ingest...")
    for file_path in files:
        try:
            print(f"  Loading: {file_path.name}")
            docs   = load_document(str(file_path))
            chunks = chunk_documents(docs)
            all_chunks.extend(chunks)
            print(f"    → {len(chunks)} chunks")
        except Exception as e:
            print(f"    ⚠ Skipped {file_path.name}: {e}")

    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks
