"""
Intelligent Document Q&A — Interactive CLI
Run: python cli.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from pipeline.vectorstore import load_index
from pipeline.rag_chain   import answer_question

DIVIDER = "─" * 60


def print_sources(sources):
    if not sources:
        return
    print("\n📚 Sources:")
    for s in sources:
        print(f"   • {s['file']} — page {s['page']}  (score: {s['score']:.3f})")


def main():
    print("🔍 Intelligent Document Q&A — CLI")
    print("Loading index...")
    try:
        index, chunks = load_index()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)

    print(f"Ready! {len(chunks)} chunks indexed.\n")
    print("Type your question (or 'quit' to exit, 'reset' to clear history).\n")

    history = []
    while True:
        print(DIVIDER)
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if question.lower() == "reset":
            history = []
            print("History cleared.\n")
            continue

        result = answer_question(question, index, chunks, chat_history=history)

        print(f"\n🤖 Answer:\n{result['answer']}")
        print_sources(result["sources"])

        history.append({"role": "user",      "content": question})
        history.append({"role": "assistant", "content": result["answer"]})
        history = history[-12:]


if __name__ == "__main__":
    main()
