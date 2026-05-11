"""
Intelligent Document Q&A — Flask REST API
Run: python api/app.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from flask import Flask, request, jsonify, render_template

from pipeline.vectorstore import load_index
from pipeline.rag_chain   import answer_question

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static",
)

# ── Load index at startup ───────────────────────────────────────────────────────
print("Loading FAISS index...")
index, chunks = load_index()
print(f"Ready. {len(chunks)} chunks indexed.")

# Per-session chat history (in-memory, keyed by session_id)
chat_sessions: dict = {}


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index_page():
    return render_template("index.html")


@app.route("/api/ask", methods=["POST"])
def ask():
    """
    POST /api/ask
    Body JSON: { "question": "...", "session_id": "optional-string", "top_k": 5 }
    """
    data = request.get_json(force=True)
    question   = (data.get("question") or "").strip()
    session_id = data.get("session_id", "default")
    top_k      = int(data.get("top_k", 5))

    if not question:
        return jsonify({"error": "Question is required"}), 400

    history = chat_sessions.get(session_id, [])

    result = answer_question(question, index, chunks, top_k=top_k,
                             chat_history=history)

    # Update session history
    history.append({"role": "user",      "content": question})
    history.append({"role": "assistant", "content": result["answer"]})
    chat_sessions[session_id] = history[-12:]    # keep last 6 turns

    return jsonify({
        "success":  True,
        "answer":   result["answer"],
        "sources":  result["sources"],
        "previews": result["chunks"],
    })


@app.route("/api/reset", methods=["POST"])
def reset_session():
    session_id = request.get_json(force=True).get("session_id", "default")
    chat_sessions.pop(session_id, None)
    return jsonify({"success": True})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "chunks": len(chunks)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
