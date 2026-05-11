"""
Intelligent Document Q&A — RAG Chain (Retrieval + Generation)
Author: Kalyani Deshmane
"""

import os
from typing import List, Tuple

from openai import OpenAI

from pipeline.vectorstore import retrieve
from pipeline.ingest import Chunk

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

LLM_MODEL      = "gpt-4o-mini"
MAX_TOKENS     = 700
TEMPERATURE    = 0.2
TOP_K_RETRIEVE = 5


# ── Prompt Builder ──────────────────────────────────────────────────────────────
def build_prompt(question: str, context_chunks: List[Chunk]) -> str:
    context_sections = []
    for i, chunk in enumerate(context_chunks, 1):
        source_label = f"[Source {i}: {os.path.basename(chunk.source)}, page {chunk.page + 1}]"
        context_sections.append(f"{source_label}\n{chunk.text}")

    context_str = "\n\n---\n\n".join(context_sections)

    return f"""You are a helpful assistant that answers questions strictly based on the provided context.

CONTEXT:
{context_str}

---

QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY using information from the context above.
- If the answer is not in the context, say: "I couldn't find relevant information in the provided documents."
- Cite sources by referencing [Source N] where applicable.
- Be concise and factual.

ANSWER:"""


# ── RAG Chain ───────────────────────────────────────────────────────────────────
def answer_question(
    question: str,
    index,
    chunks: List[Chunk],
    top_k: int = TOP_K_RETRIEVE,
    chat_history: List[dict] = None,
) -> dict:
    """
    Full RAG pipeline:
    1. Retrieve top-k relevant chunks
    2. Build grounded prompt
    3. Generate answer via LLM
    """
    # --- Retrieve ---
    retrieved: List[Tuple[Chunk, float]] = retrieve(question, index, chunks, top_k)
    if not retrieved:
        return {
            "answer":   "No relevant documents found.",
            "sources":  [],
            "chunks":   [],
        }

    context_chunks = [chunk for chunk, _score in retrieved]
    scores         = [score for _chunk, score in retrieved]

    # --- Generate ---
    system_msg = {"role": "system", "content": "You are a precise document Q&A assistant."}
    user_msg   = {"role": "user",   "content": build_prompt(question, context_chunks)}

    messages = [system_msg]
    if chat_history:
        messages.extend(chat_history[-6:])   # include last 3 turns for context
    messages.append(user_msg)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )

    answer = response.choices[0].message.content.strip()

    # --- Format sources ---
    sources = []
    seen = set()
    for chunk, score in zip(context_chunks, scores):
        key = (chunk.source, chunk.page)
        if key not in seen:
            seen.add(key)
            sources.append({
                "file":  os.path.basename(chunk.source),
                "page":  chunk.page + 1,
                "score": round(score, 4),
            })

    return {
        "answer":  answer,
        "sources": sources,
        "chunks":  [c.text[:200] + "…" for c in context_chunks],
    }
