# ContextIQ

An evaluated Retrieval-Augmented Generation (RAG) application that ingests documents, retrieves relevant passages, and generates grounded answers with source citations.

Built as a portfolio project demonstrating end-to-end RAG pipeline design, evaluation, and experimentation.

## Features (Planned)

- PDF and TXT document ingestion with page-level metadata
- Configurable text chunking (size, overlap)
- Local dense embeddings (Sentence Transformers)
- FAISS vector search with top-k retrieval
- LLM-powered answer generation with source citations (Groq)
- Unsupported-question detection
- Retrieval evaluation: Hit@k, Recall@k, MRR
- Generation evaluation: faithfulness and answer correctness
- Controlled experiments on chunk size, top-k, and reranking
- React dashboard with document library, chat interface, and evaluation charts

## Tech Stack

| Layer       | Technology                |
|-------------|---------------------------|
| Frontend    | React, Vite, TypeScript   |
| Backend     | Python, Flask             |
| LLM         | Groq API                  |
| Embeddings  | Sentence Transformers     |
| Vector DB   | FAISS                     |
| PDF Parsing | PyMuPDF                   |
| Metadata    | SQLite                    |
| Charts      | Recharts                  |

## Project Structure

```
Context_AI/
├── backend/
│   ├── app/                  # Flask application
│   │   ├── routes/           # API endpoints
│   │   ├── ingestion/        # Document loading
│   │   ├── chunking/         # Text splitting
│   │   ├── embeddings/       # Vector encoding
│   │   ├── retrieval/        # Passage search
│   │   ├── generation/       # LLM answer generation
│   │   └── evaluation/       # Metrics computation
│   ├── tests/                # pytest test suite
│   ├── data/
│   │   ├── documents/        # Source files
│   │   └── index/            # FAISS index
│   ├── requirements.txt
│   └── run.py
├── frontend/                 # React + Vite + TypeScript
├── evaluation/
│   └── test_dataset.jsonl    # Gold-standard Q&A pairs
├── SPEC.md                   # Full specification
├── DECISIONS.md              # Technical decision log
└── README.md
```

## Getting Started

> Detailed setup instructions will be added as milestones are completed.

### Prerequisites

- Python 3.10+
- Node.js 18+
- A Groq API key (free tier works)

### Quick Start

```bash
# Backend
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Add your Groq API key
python run.py

# Frontend
cd frontend
npm install
npm run dev
```

## Development Milestones

See [SPEC.md](SPEC.md) for the full milestone plan.

| Status | Milestone |
|--------|-----------|
| ✅     | 0. Project structure and documentation |
| ✅     | 1. Flask health endpoint + React frontend |
| ⬜     | 2. PDF/TXT ingestion |
| ⬜     | 3. Configurable chunking |
| ⬜     | 4. Embeddings and FAISS indexing |
| ⬜     | 5. Top-k retrieval |
| ⬜     | 6. Groq generation with citations |
| ⬜     | 7. Evaluation dataset and metrics |
| ⬜     | 8. Experiments and reranking |
| ⬜     | 9. React UI (library, chat, dashboard) |
| ⬜     | 10. Integration, reliability, deployment |

## Documentation

- [SPEC.md](SPEC.md) — Full project specification
- [DECISIONS.md](DECISIONS.md) — Technical decision log with rationale

## License

MIT
