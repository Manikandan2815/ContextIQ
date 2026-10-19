# ContextIQ — Project Specification

## 1. Overview

ContextIQ is an **evaluated Retrieval-Augmented Generation (RAG)** application built as a portfolio project for an AI Engineering resume. It ingests PDF and TXT documents, chunks them, builds a vector index, retrieves relevant passages for a user query, and generates grounded answers with source citations using a large language model.

Every architectural decision is documented. The system is evaluated with reproducible metrics (Hit@k, Recall@k, MRR, faithfulness, answer correctness) and supports controlled experiments on chunk size, top-k, and reranking.

---

## 2. Architecture

```
User ──► React/Vite/TS Frontend
              │  REST (JSON)
              ▼
         Flask Backend
         ┌────────────────────────────────────┐
         │  Ingestion  → Chunking → Embeddings│
         │                              │      │
         │                         FAISS Index │
         │                              │      │
         │  Query → Retrieval → Generation     │
         │              (top-k)    (Groq LLM)  │
         └────────────────────────────────────┘
              │
         Evaluation Scripts  ──► Metrics JSON
```

### Component Responsibilities

| Component      | Responsibility                                        | Key Library           |
|----------------|-------------------------------------------------------|-----------------------|
| **Ingestion**  | Load PDF/TXT files, extract text and page metadata    | PyMuPDF (`fitz`)      |
| **Chunking**   | Split text into overlapping windows of configurable size | Python stdlib       |
| **Embeddings** | Encode chunks into dense vectors                      | Sentence Transformers |
| **Indexing**    | Store and search vectors                             | FAISS                 |
| **Retrieval**  | Return top-k chunks for a query                      | FAISS + cosine sim    |
| **Generation** | Produce grounded answers with citations              | Groq API              |
| **Evaluation** | Compute retrieval and generation quality metrics     | Custom Python scripts |
| **Frontend**   | Document library, chat UI, evaluation dashboard      | React, Vite, Recharts |
| **Metadata**   | Store document/chunk metadata when needed            | SQLite                |

---

## 3. Technology Stack

| Layer        | Choice                | Reason                                                  |
|--------------|-----------------------|---------------------------------------------------------|
| Frontend     | React + Vite + TS     | Fast dev server, type safety, industry standard         |
| Backend      | Python + Flask        | Lightweight, beginner-friendly, good ML ecosystem       |
| LLM          | Groq API              | Fast inference, simple REST, free tier available        |
| Embeddings   | Sentence Transformers | Runs locally, no API cost, high-quality embeddings      |
| Vector DB    | FAISS                 | In-process, no external service, battle-tested          |
| PDF parsing  | PyMuPDF               | Fast, accurate, preserves page numbers                  |
| Metadata     | SQLite                | Zero-config, file-based, sufficient for this scale      |
| Evaluation   | Custom scripts + JSONL| Full control over metrics, reproducible, transparent    |
| Charts       | Recharts              | React-native, declarative, easy to integrate            |

---

## 4. Data Flow

1. **Ingestion**: User uploads or the system loads a PDF/TXT → raw text + page metadata.
2. **Chunking**: Raw text is split into overlapping chunks (configurable `chunk_size` and `overlap`).
3. **Embedding**: Each chunk is encoded with a Sentence Transformer model → a NumPy vector.
4. **Indexing**: Vectors are added to a FAISS index; chunk metadata is stored alongside.
5. **Query**: User submits a question → the question is embedded → FAISS returns top-k nearest chunks.
6. **Generation**: Top-k chunks + the question are sent to Groq → the LLM returns an answer with source citations.
7. **Evaluation**: Gold-standard Q&A pairs are compared against retrieved chunks and generated answers → metrics are computed and stored.

---

## 5. API Endpoints (Planned)

| Method | Path                  | Purpose                          | Milestone |
|--------|-----------------------|----------------------------------|-----------|
| GET    | `/api/health`         | Liveness check                   | M1        |
| POST   | `/api/ingest`         | Upload and ingest a document     | M2        |
| GET    | `/api/documents`      | List ingested documents          | M2        |
| POST   | `/api/query`          | Ask a question, get RAG answer   | M5–M6     |
| GET    | `/api/evaluation`     | Fetch latest evaluation results  | M7        |
| POST   | `/api/experiments`    | Run a parameter experiment       | M8        |

---

## 6. Development Milestones

| #  | Milestone                                             | Deliverables                                    |
|----|-------------------------------------------------------|-------------------------------------------------|
| 0  | Inspect workspace, create structure and docs          | Folder tree, SPEC.md, README.md, DECISIONS.md   |
| 1  | Flask health endpoint + React frontend connectivity   | `/api/health`, React app, proxy, passing test    |
| 2  | PDF/TXT ingestion with page metadata                  | Ingestion module, upload route, metadata store   |
| 3  | Configurable chunking with tests                      | Chunking module, parametrised pytest suite       |
| 4  | Local embeddings and FAISS indexing                    | Embedding module, FAISS index build/save/load    |
| 5  | Top-k retrieval and passage inspection                | Retrieval route, CLI/API passage viewer          |
| 6  | Groq generation with citations + unsupported handling | Generation module, prompt template, guard rails  |
| 7  | Evaluation dataset + retrieval & generation metrics   | JSONL test set, Hit@k, Recall@k, MRR, faithfulness, correctness |
| 8  | Experiments (chunk size, top-k) + optional reranking  | Parameter sweep, comparison tables, reranker     |
| 9  | React document library, chat UI, eval dashboard       | Three main frontend views, Recharts integration  |
| 10 | Integration tests, reliability, docs, deployment prep | End-to-end tests, architecture diagram, deploy config |

---

## 7. Evaluation Plan

### 7a. Retrieval Metrics (computed per query, averaged over the test set)

* **Hit@k**: Is at least one relevant chunk in the top-k results? (binary)
* **Recall@k**: What fraction of all relevant chunks appear in the top-k?
* **MRR (Mean Reciprocal Rank)**: How high is the first relevant chunk ranked?

### 7b. Generation Metrics

* **Faithfulness**: Is the answer grounded in the retrieved passages? (LLM-as-judge or manual)
* **Answer Correctness**: Does the answer match the gold-standard reference? (LLM-as-judge or manual)

### 7c. Test Dataset

A manually curated JSONL file (`evaluation/test_dataset.jsonl`) where each line contains:

```json
{
  "query": "What is ...",
  "relevant_chunk_ids": ["doc1_chunk_3", "doc1_chunk_4"],
  "reference_answer": "The answer is ..."
}
```

### 7d. Experiments

* **Chunk size**: Compare 256, 512, 1024 tokens with fixed overlap ratio.
* **Top-k**: Compare k = 3, 5, 10.
* **Reranking**: Add a cross-encoder reranker after FAISS retrieval and compare.

---

## 8. Security & Configuration

* All API keys (Groq) are stored in `.env` and loaded via `python-dotenv`.
* `.env` is listed in `.gitignore` and never committed.
* A `.env.example` file shows required variables without real values.
* CORS is configured to allow only the frontend origin in production.

---

## 9. Constraints

* No external vector database services (Pinecone, Weaviate, etc.) — FAISS only.
* No LangChain or LlamaIndex — all pipeline logic is hand-written for learning.
* Embeddings run locally — no paid embedding API.
* Evaluation is script-based — no third-party eval platforms.
