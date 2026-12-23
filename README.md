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
│   │   ├── reranking/        # Optional cross-encoder reranker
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
| ✅     | 2. PDF/TXT ingestion |
| ✅     | 3. Configurable chunking |
| ✅     | 4. Embeddings and FAISS indexing |
| ✅     | 5. Top-k retrieval |
| ✅     | 6. Groq generation with citations |
| ✅     | 7. Evaluation dataset and metrics |
| ✅     | 8. Parameter experiments and cross-encoder reranking |
| ⬜     | 9. React UI (library, chat, dashboard) |
| ⬜     | 10. Integration, reliability, deployment |

## Retrieval Architecture (Milestone 5)

ContextIQ implements a decoupled semantic retrieval service in `backend/app/retrieval/`:

- **Query Embeddings**: Natural language user questions are transformed into 384-dimensional dense vectors using Sentence Transformers (`all-MiniLM-L6-v2`) and normalized to unit $L_2$ length.
- **Top-k Retrieval**: Searches the pre-built `FAISSIndex` using inner product similarity (`IndexFlatIP`), returning the top $k$ closest passages (default: 4). Configurable $k$ enables rigorous recall vs. precision parameter sweeps.
- **Similarity Scores**: Because both chunk embeddings and query vectors are unit-normalized ($||v||_2 = 1.0$), FAISS inner products equal exact cosine similarity values between -1.0 and +1.0. Strong semantic matches score above 0.5.
- **Retrieval vs. Generation**: Retrieval isolates the "R" in RAG. It strictly returns ranked passages with verified provenance (file, page number, chunk ID, text, score). It deliberately does *not* call an LLM, synthesize answers, or risk hallucination, allowing retrieval precision to be benchmarked independently before answer generation (Milestone 6).

## Evaluation (Milestone 7)

The evaluation pipeline lives in `backend/app/evaluation/` and is driven by `backend/run_evaluation.py`:

- **Sample corpus**: `backend/data/documents/` contains two TXT notes and a two-page PDF guide used to build and evaluate the index.
- **Gold dataset**: `evaluation/test_dataset.jsonl` has 23 curated questions (20 answerable, 3 unanswerable) with gold chunk IDs and reference answers.
- **Retrieval metrics**: Hit@k, Recall@k, and MRR averaged over answerable questions.
- **Generation metrics**: faithfulness and answer correctness scored by a Groq LLM judge at temperature 0, with a deterministic lexical fallback (token F1 and context token support) when the judge is disabled or unavailable.
- **Results**: saved to `evaluation/results/metrics.json` and exposed by `GET /api/evaluation`.

```bash
cd backend
python build_index.py                 # build FAISS index + chunks.json manifest
python run_evaluation.py              # full evaluation (retrieval + Groq generation/judge)
python run_evaluation.py --skip-generation   # retrieval-only offline run
python run_evaluation.py --no-judge          # lexical generation metrics only
```

## Experiments (Milestone 8)

`backend/run_experiments.py` runs the existing evaluation for every combination of `chunk_size` in `[300, 500, 800]` and `top_k` in `[3, 5]`:

- Overlap is fixed at the default 50 characters for all settings.
- Each combination rebuilds a fresh FAISS index in a temporary directory; the main index is never modified.
- Gold chunk IDs are remapped from the baseline 500/50 chunking to each experiment chunk size by overlapping source character spans.
- Full results (including per-query details) are saved to `evaluation/experiments.json`, and one summary table plus the best setting are printed.

```bash
cd backend
python run_experiments.py              # full run with Groq judge
python run_experiments.py --no-judge   # deterministic lexical generation metrics
```

Current results and the chosen setting are recorded in Decision 021 of `DECISIONS.md`.

### Cross-Encoder Reranking

`backend/app/reranking/` adds an optional local cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, included with `sentence-transformers`). When a `CrossEncoderReranker` is passed to `Retriever`, FAISS first fetches a wider candidate pool (default 10) and the cross-encoder reorders those candidates down to `top_k`. The original FAISS similarity score is kept in `metadata["retrieval_score"]`. Without a reranker, retrieval behaves exactly as before.

`backend/run_reranking_experiment.py` compares FAISS-only retrieval with reranked retrieval across every `chunk_size` × `top_k` setting, saving full results to `evaluation/reranking.json` and printing one comparison table plus deltas:

```bash
cd backend
python run_reranking_experiment.py                    # full evaluation
python run_reranking_experiment.py --skip-generation  # retrieval metrics only
python run_reranking_experiment.py --no-judge         # lexical generation metrics
```

Current reranking results and the chosen setting are recorded in Decision 022 of `DECISIONS.md`.

## Documentation

- [SPEC.md](SPEC.md) — Full project specification
- [DECISIONS.md](DECISIONS.md) — Technical decision log with rationale

## License

MIT
