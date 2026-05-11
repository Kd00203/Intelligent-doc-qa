# 🔍 Intelligent Document Q&A System — RAG Pipeline

A **Retrieval-Augmented Generation (RAG)** system that lets you ask natural language questions over your own documents (PDFs, Word files, text). Combines **FAISS** semantic vector search with **OpenAI GPT** for grounded, source-cited answers.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green)
![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?logo=openai)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-orange)

---

## 📌 Features

- **Multi-format ingestion** — PDF, DOCX, TXT, Markdown
- **Smart chunking** with `RecursiveCharacterTextSplitter` (overlap-aware)
- **OpenAI embeddings** (`text-embedding-3-small`) stored in a **FAISS** vector index
- **GPT-4o-mini** for answer generation grounded strictly in retrieved context
- **Multi-turn conversation** support with sliding-window history
- **Source citations** in every answer (file name + page number)
- **Flask REST API** + interactive **CLI**

---

## 🗂 Project Structure

```
intelligent-doc-qa/
│
├── pipeline/
│   ├── ingest.py          # Document loading & chunking
│   ├── vectorstore.py     # Embedding + FAISS index build/load/retrieve
│   ├── rag_chain.py       # Prompt building + LLM generation
│   └── build_index.py     # One-time index builder script
│
├── api/
│   └── app.py             # Flask REST API
│
├── cli.py                 # Interactive terminal Q&A
│
├── data/
│   └── documents/         # ← Drop your documents here
│
├── tests/
│   └── test_pipeline.py
│
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/intelligent-doc-qa.git
cd intelligent-doc-qa
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set your OpenAI API key
```bash
cp .env.example .env
# Edit .env and add your key: OPENAI_API_KEY=sk-...
```

---

## 🚀 Usage

### Step 1 — Add your documents
Place PDF, DOCX, or TXT files in the `data/documents/` folder.

### Step 2 — Build the vector index
```bash
python pipeline/build_index.py
```
This embeds all documents and saves the FAISS index to `data/`.

### Step 3A — Run the CLI
```bash
python cli.py
```
```
You: What is the main topic of the document?
🤖 Answer: The document covers ... [Source 1: report.pdf, page 3]
📚 Sources:
   • report.pdf — page 3  (score: 0.871)
```

### Step 3B — Run the Flask API
```bash
python api/app.py
```

**Ask a question:**
```bash
curl -X POST http://localhost:5001/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings?", "session_id": "user1"}'
```

**Response:**
```json
{
  "success": true,
  "answer": "The key findings are... [Source 1]",
  "sources": [
    {"file": "report.pdf", "page": 5, "score": 0.882}
  ]
}
```

---

## 🏗 Architecture

```
User Query
    │
    ▼
[Embedding]  →  text-embedding-3-small (OpenAI)
    │
    ▼
[FAISS Retrieval]  →  cosine similarity, top-k chunks
    │
    ▼
[Prompt Builder]  →  context + question + instructions
    │
    ▼
[LLM Generation]  →  GPT-4o-mini (grounded answer)
    │
    ▼
Answer + Sources
```

---

## 🛠 Tech Stack

| Component        | Technology                        |
|------------------|-----------------------------------|
| Document Loading | LangChain loaders                 |
| Chunking         | RecursiveCharacterTextSplitter    |
| Embeddings       | OpenAI text-embedding-3-small     |
| Vector Store     | FAISS (faiss-cpu)                 |
| LLM              | GPT-4o-mini via OpenAI API        |
| Backend API      | Flask                             |

---

## 📝 License

MIT License

---

## 👩‍💻 Author

**Kalyani Deshmane** — AI/ML Engineer  
📧 kalyanideshmane3@gmail.com | [GitHub](https://github.com/Kd00203)
