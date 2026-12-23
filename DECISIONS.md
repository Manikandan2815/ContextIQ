# Technical Decisions Log

Every significant technical choice is recorded here with its reasoning. This makes the project credible for portfolio review and helps future-me understand *why* things are the way they are.

---

## Decision 001 — Hand-written pipeline (no LangChain / LlamaIndex)

**Date**: 2026-10-19
**Status**: Accepted

**Context**: Frameworks like LangChain and LlamaIndex provide convenient abstractions for RAG pipelines. However, this is a learning and portfolio project.

**Decision**: Implement every pipeline stage (ingestion, chunking, embedding, retrieval, generation, evaluation) from scratch using only focused libraries (PyMuPDF, Sentence Transformers, FAISS, Groq SDK).

**Rationale**:
- Demonstrates deep understanding of each RAG component.
- Makes the project a stronger resume signal — interviewers can see I understand what happens inside the abstractions.
- Gives full control over evaluation and experimentation.

---

## Decision 002 — FAISS for vector search (not Pinecone / Weaviate / Chroma)

**Date**: 2026-10-19
**Status**: Accepted

**Context**: Many RAG tutorials use managed vector databases. Our document corpus is small enough to fit in memory.

**Decision**: Use FAISS (CPU, flat index) for vector storage and similarity search.

**Rationale**:
- Zero external services — everything runs locally.
- FAISS is battle-tested at Meta scale; overkill quality-wise for our needs but zero-cost.
- Index files can be saved/loaded from disk, so persistence is simple.
- Keeps deployment simple (no database server to manage).

---

## Decision 003 — Sentence Transformers for local embeddings

**Date**: 2026-10-19
**Status**: Accepted

**Context**: We need dense vector representations of text chunks. Options: OpenAI embeddings (paid API), Cohere (paid), or local models.

**Decision**: Use the `sentence-transformers` library with `all-MiniLM-L6-v2` (384-dim, ~80 MB).

**Rationale**:
- Free — no API costs during development or evaluation.
- Runs locally — no network latency during indexing.
- `all-MiniLM-L6-v2` is a well-benchmarked model with a good speed/quality trade-off.
- Can be swapped for a larger model later if needed.

---

## Decision 004 — Groq for LLM generation

**Date**: 2026-10-19
**Status**: Accepted

**Context**: We need an LLM to generate answers from retrieved context. Options: OpenAI, Anthropic, local models, Groq.

**Decision**: Use Groq API with a model like `llama-3.1-8b-instant` or `mixtral-8x7b-32768`.

**Rationale**:
- Extremely fast inference (custom LPU hardware).
- Generous free tier for development.
- Simple REST API, easy to integrate.
- API key is stored server-side only — never exposed to the frontend.

---

## Decision 005 — Separate frontend and backend

**Date**: 2026-10-19
**Status**: Accepted

**Context**: We could build a monolithic Flask app with Jinja templates or separate the UI.

**Decision**: React + Vite + TypeScript frontend communicating with Flask via REST API.

**Rationale**:
- Mirrors real-world production architectures.
- Allows independent development and testing of each layer.
- TypeScript catches frontend bugs at compile time.
- Vite provides near-instant hot reload during development.

---

## Decision 006 — PyMuPDF for PDF extraction

**Date**: 2026-10-19
**Status**: Accepted

**Context**: Need to extract text from PDFs while preserving page numbers for citation. Alternatives considered: `pypdf`, `pdfplumber`, `unstructured`.

**Decision**: Use PyMuPDF (`pymupdf`, version 2.0+) for PDF text extraction.

**Rationale**:
- C-based MuPDF engine provides high performance and low memory footprint compared to pure-Python parsers.
- Page-level iteration (`doc[page_index]`) maps directly to 1-indexed document pages, making source citations (`[filename, page N]`) deterministic.
- Modern `pymupdf` package eliminates legacy `fitz` deprecation warnings.
- Robust error handling for corrupt, empty, encrypted, or image-only PDFs.

---

## Decision 011 — Unified Document and Page Data Model

**Date**: 2026-10-19
**Status**: Accepted

**Context**: Downstream chunking and embedding pipelines need a consistent schema regardless of whether the input file was a multi-page PDF or a single-page TXT.

**Decision**: Define typed dataclasses `DocumentPage` and `IngestedDocument`. TXT files are treated as 1-page documents, providing identical access patterns (`doc.pages[i].text`, `doc.pages[i].metadata`).

**Rationale**:
- Decouples downstream stages (chunking, indexing) from file format specifics.
- Provides native serialization (`.to_dict()`) for REST APIs and logging.
- Guarantees `source`, `page`, and `file_type` metadata are attached to every page.

---

## Decision 007 — SQLite for metadata storage

**Date**: 2026-10-19
**Status**: Accepted

**Context**: We need to store document metadata (filename, upload date, page count) and chunk metadata (chunk ID, source doc, page number). The data volume is small.

**Decision**: Use SQLite via Python's built-in `sqlite3` module.

**Rationale**:
- Zero configuration — it's a single file.
- Included in Python's standard library.
- More than sufficient for our metadata volume.
- Can be upgraded to PostgreSQL later if needed without changing query logic much.

---

## Decision 008 — Custom evaluation scripts (no RAGAS / DeepEval)

**Date**: 2026-10-19
**Status**: Accepted

**Context**: Frameworks like RAGAS provide automated RAG evaluation. However, they are opaque and add heavy dependencies.

**Decision**: Write custom Python scripts to compute Hit@k, Recall@k, MRR, faithfulness, and answer correctness.

**Rationale**:
- Full transparency into how each metric is calculated.
- Manually verified test dataset ensures evaluation integrity.
- Easier to extend with custom experiments (chunk size sweeps, reranking comparisons).
- Avoids "black-box metric" criticism in interviews.

---

## Decision 009 — Flask App Factory Pattern

**Date**: 2026-10-19
**Status**: Accepted

**Context**: We need to configure the Flask application and register routes for testing and production runtime.

**Decision**: Implement the `create_app()` factory function pattern instead of declaring a global `app = Flask(__name__)` instance.

**Rationale**:
- Avoids global state and circular imports.
- Allows test suites (e.g. `pytest`) to instantiate isolated test applications without side effects.
- Organizes routes into cohesive Flask blueprints (`health_bp`).

---

## Decision 010 — Dual Connectivity: Explicit CORS and Vite Dev Proxy

**Date**: 2026-10-19
**Status**: Accepted

**Context**: During development, the React frontend runs on port 5173 while Flask runs on port 5000. Browser security blocks unauthorized cross-origin requests.

**Decision**: Configure `flask-cors` on the backend restricted specifically to `http://localhost:5173`, and configure Vite's dev server proxy to forward `/api` requests to `http://localhost:5000`.

**Rationale**:
- Explicit origin restriction (`origins=["http://localhost:5173"]`) prevents wildcard security vulnerabilities (`*`).
- The Vite proxy provides seamless relative URL calls (`/api/...`) during development and production previews.
- Ensures robust testing across multiple development environments.

---

## Decision 012 — Initial Character Chunk Size (500) and Overlap (50)

**Date**: 2026-10-19
**Status**: Accepted

**Context**: RAG retrieval requires breaking down lengthy documents into passages small enough to fit within embedding model context windows and specific enough to yield high retrieval relevance.

**Decision**: Implement a sliding-window character chunker with a default `chunk_size` of 500 characters and `overlap` of 50 characters (10% overlap).

**Rationale**:
- 500 characters corresponds to approximately 80–120 English tokens, well within the 256/512 token ceiling of lightweight sentence embedding models like `all-MiniLM-L6-v2`.
- A 50-character overlap (step = 450) mitigates the "boundary loss" problem, where a crucial concept or entity is bisected across consecutive chunks.
- Parameters are passed as configurable arguments to facilitate Milestone 8 parameter sweeps (e.g., comparing 256, 512, 1024).

**Known Limitations**:
- Fixed-character chunking can cut across words or sentences if not tokenized or boundary-aware.
- Tables, bulleted lists, and structured code blocks may lose syntactic integrity when split naively by character count.

---

## Decision 013 — Strict Page-Boundary Isolation for Chunks

**Date**: 2026-10-19
**Status**: Accepted

**Context**: In multi-page PDFs, chunks could either cross page boundaries to maintain exact window sizes or be strictly bounded by physical pages.

**Decision**: Chunks are generated strictly *within* each individual document page. Text across distinct pages is never fused into a single chunk.

**Rationale**:
- Every retrieved chunk has unambiguous, single-page provenance (`[filename.pdf, Page 3]`), preventing citation ambiguity.
- Simplifies document metadata tracking and downstream evaluation of retrieval correctness.
- PDF pages frequently end at logical section or thematic breaks, making page boundaries natural segmentation points.

## Decision 014 — Cosine Similarity via L2 Normalization and FAISS IndexFlatIP

**Date**: 2026-10-19
**Status**: Accepted

**Context**: FAISS natively supports Euclidean ($L_2$) distance (`IndexFlatL2`) and Inner Product (`IndexFlatIP`). Dense semantic search in RAG typically requires Cosine Similarity so that vector magnitude (text length) does not bias relevance scores.

**Decision**: Normalize all vectors to unit Euclidean norm ($||v||_2 = 1.0$) upon generation, and use `faiss.IndexFlatIP` for indexing and querying.

**Rationale**:
- For unit vectors $u$ and $v$, the inner product $u \cdot v$ is mathematically identical to their cosine similarity: $\cos(u, v) = \frac{u \cdot v}{\|u\| \|v\|} = u \cdot v$.
- `IndexFlatIP` computes dot products at hardware C++/BLAS speed, yielding exact (non-approximated) cosine similarity without needing distance inversion formulas.
- Output similarity scores are directly interpretable between -1.0 and 1.0 (with positive semantic matches typically scoring > 0.4).

---

## Decision 015 — Parallel Companion Metadata Store for FAISS Vector Provenance

**Date**: 2026-10-19
**Status**: Accepted

**Context**: FAISS is a specialized C++ matrix library optimized exclusively for floating-point calculations. It does not store string payloads, filenames, or arbitrary JSON metadata alongside vectors.

**Decision**: Maintain a companion metadata store (`List[Dict[str, Any]]`) alongside the FAISS index, where integer row index $i$ in FAISS corresponds 1:1 with element $i$ in the metadata store.

**Rationale**:
- Completely decouples high-performance vector arithmetic from structured application data.
- Allows saving the raw index via `faiss.write_index` and metadata via standard `json.dump`, keeping persistence straightforward and transparent without external database drivers.
- Facilitates quick inspection and debugging of retrieved passages.

---

## Decision 016 — Configurable Top-k Semantic Retrieval Service

**Date**: 2026-10-19
**Status**: Accepted

**Context**: Once documents are chunked and indexed in FAISS, a user question must be mapped to the most relevant passages. We need a clean, decoupled retrieval interface that handles question validation, vector encoding, nearest-neighbor searching, and result ranking without mixing LLM generation logic.

**Decision**: Implement a dedicated `Retriever` class and `retrieve_relevant_chunks()` functional helper in `backend/app/retrieval/service.py` with configurable `top_k` (default: 4).

**Rationale**:
- **Query Embeddings**: The user question is encoded into the identical 384-dimensional latent space using `all-MiniLM-L6-v2` and normalized to unit $L_2$ norm. This ensures the query vector directly aligns with indexed document chunk vectors.
- **Top-k Retrieval**: Rather than returning all documents or relying on arbitrary threshold cutoffs, top-k retrieval retrieves the $k$ closest neighbors in vector space. A default of $k=4$ provides sufficient context (~2000 characters) for an 8k context LLM without saturating prompt token budgets or introducing excessive distracting noise.
- **Configurable $k$**: Exposing $k$ as a parameter enables evaluation sweeps in Milestone 8 (e.g. testing Recall@1, Recall@3, Recall@5).
- **Graceful Edge Cases**: Returns an empty list (`[]`) if the index is uninitialized or contains 0 vectors, preventing crashes when querying an empty library.

---

## Decision 017 — Strict Separation of Retrieval and Answer Generation

**Date**: 2026-10-19
**Status**: Accepted

**Context**: In many beginner RAG implementations, retrieval and LLM response generation are coupled in a single function (e.g., `ask_question(query)` directly calls OpenAI or Groq). 

**Decision**: Strictly separate semantic retrieval (`Retriever.retrieve()`) from response generation (`Generator.generate()`). Retrieval terminates at ranked `SearchResult` objects carrying text, scores, and metadata. Answer synthesis is reserved for Milestone 6.

**Rationale**:
- **Modular Evaluation**: Retrieval quality (Hit@k, MRR) can be measured and debugged completely independently of LLM hallucinations or prompt formatting errors.
- **Observability and Citations**: Developers and end-users can inspect the exact passages, page numbers, and similarity scores retrieved before any LLM generates an answer.
- **Cost & Latency Control**: If retrieval returns zero results or scores below an acceptable relevance threshold, the system can choose not to call paid or rate-limited LLM inference APIs at all.
- **Similarity Score Transparency**: Cosine similarity scores from FAISS dot products ($[-1.0, 1.0]$) quantify how close the query is to each chunk in embedding space, providing confidence metrics for downstream components.

---

## Decision 018 — Grounded Answer Generation with Groq, Low Temperature, and Citations

**Date**: 2026-12-05
**Status**: Accepted

**Context**: Once Milestone 5 retrieves the top-$k$ relevant document chunks, the system needs an LLM to synthesize a clear, factual response without inventing information or hiding where facts came from.

**Decision**: Implement `build_prompt()` and `generate_answer()` in `backend/app/generation/service.py` using the Groq Python SDK (`openai/gpt-oss-20b`, configurable via `GROQ_MODEL`; originally configured with `llama-3.1-8b-instant`, which was later retired from the Groq API), temperature `0.1`, a strict "answer only from context" system instruction, and numbered `[1]`, `[2]` source citations.

**Rationale**:
- **Why Groq**: Groq provides ultra-fast inference via LPU hardware with a free developer tier and a clean official Python SDK, making interactive RAG responses and testing fast without paid GPU hosting.
- **Why low temperature (`0.1`)**: Near-zero temperature makes token selection deterministic and conservative, minimizing creative extrapolation and keeping answers tightly aligned with the retrieved text.
- **Why "answer only from context" prompt**: Explicitly restricting the model to the provided passages—and defining an exact fallback string (`"I don't know based on the provided documents."`)—prevents the LLM from relying on parametric memory when documents lack the answer. Returning early when zero chunks are retrieved also avoids unnecessary API calls.
- **Why citations (`[1]`, `[2]` with file name and page)**: Labelling each context chunk with its index, source filename, and page number lets users verify every claim directly against the original document and enables future faithfulness evaluation in Milestone 7.

---

## Decision 019 — Custom Evaluation Metrics with Groq LLM Judge and Lexical Fallback

**Date**: 2026-12-23
**Status**: Accepted

**Context**: Milestone 7 requires reproducible retrieval and generation metrics computed from a manually curated gold dataset, without a third-party evaluation platform.

**Decision**: Implement pure metric functions and a runner in `backend/app/evaluation/`, use `evaluation/test_dataset.jsonl` as the gold JSONL dataset (comments and blank lines ignored), and score generation with a Groq LLM judge at temperature 0 that falls back to deterministic lexical metrics on API failure or when disabled.

**Rationale**:
- **Retrieval metrics**: Hit@k, Recall@k, and MRR are computed over answerable questions (non-empty `relevant_chunk_ids`) and averaged, keeping ranking quality measurable independently of generation.
- **Unanswerable questions**: Represented with an empty `relevant_chunk_ids` list and the standard fallback reference answer; tracked via negative refusal accuracy rather than retrieval averages.
- **LLM judge + lexical fallback**: The Groq judge captures semantic faithfulness and correctness, while token-level F1 and context token support keep evaluation fully offline, deterministic, and testable without API keys. An exact refusal answer is treated as faithful.
- **Chunk ID coupling**: Gold chunk IDs follow the `filename_p_chunk` pattern, so the dataset must be re-authored or remapped if chunk size or overlap changes (relevant to Milestone 8 experiments).
- **Dependency injection**: The runner accepts retriever, generator, and judge client as parameters so tests run without loading embedding models or making network calls.

---

## Decision 020 — Default Groq Model Updated to openai/gpt-oss-20b

**Date**: 2026-12-23
**Status**: Accepted

**Context**: During the first live Milestone 7 evaluation run, Groq returned a 404 `model_not_found` error for `llama-3.1-8b-instant`; the model was no longer available to the account/project.

**Decision**: Change `DEFAULT_GROQ_MODEL` in `backend/app/generation/service.py` to `openai/gpt-oss-20b` and update `.env.example` (and local `.env`) accordingly. `GROQ_MODEL` remains fully configurable.

**Rationale**:
- `openai/gpt-oss-20b` is available on the current Groq models endpoint and produces fast, grounded answers.
- Keeping the model in an environment variable avoids code changes when Groq retires or renames models again.

---

## Decision 021 — Milestone 8 Parameter Experiments: Chunk Size and top_k Grid

**Date**: 2026-12-23
**Status**: Accepted

**Context**: Milestone 8 requires controlled comparison of chunk size and retrieval depth using the existing evaluation pipeline. The gold dataset chunk IDs were authored against the default 500/50 chunking, so IDs for other chunk sizes must be remapped for retrieval metrics to remain valid.

**Decision**: Add `backend/run_experiments.py`, which evaluates every combination of `chunk_size` in `[300, 500, 800]` and `top_k` in `[3, 5]` (overlap fixed at 50 chars). For each combination it rebuilds the FAISS index inside a temporary directory, remaps gold `relevant_chunk_ids` by overlapping character spans on the same page, runs the existing `evaluate_dataset()`, saves all results to `evaluation/experiments.json`, and prints one table plus the best setting. The best setting is chosen by the equal-weight mean of Hit@k, Recall@k, MRR, faithfulness, answer correctness, and negative refusal accuracy, with ties broken by lower `top_k` then smaller `chunk_size`. Reranking is deliberately not added yet.

**Results** (23 examples: 20 answerable, 3 unanswerable; 3 source documents; chunk counts vary per setting):

| chunk_size | top_k | Hit@k | Recall@k | MRR | Faithfulness | Answer correctness | Negative refusal accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 3 | 1.0000 | 0.5192 | 0.9167 | 0.7912 | 0.5942 | 0.6667 |
| 300 | 5 | 1.0000 | 0.6275 | 0.9167 | 0.8237 | 0.6190 | 0.6667 |
| 500 | 3 | 1.0000 | 0.5375 | 0.9500 | 0.8491 | 0.6653 | 0.6667 |
| 500 | 5 | 1.0000 | 0.6000 | 0.9500 | 0.8364 | 0.6245 | 0.6667 |
| 800 | 3 | 1.0000 | 0.8750 | 0.9167 | 0.8816 | 0.6460 | 0.6667 |
| 800 | 5 | 1.0000 | 0.9000 | 0.9167 | 0.8662 | 0.5910 | 0.6667 |

**Chosen settings**: `chunk_size=800`, `top_k=3`, composite score `0.8310` (highest). It has the best faithfulness and answer correctness among the 800 settings and the highest overall composite. `chunk_size=800, top_k=5` has slightly higher Recall@k (0.9000 vs 0.8750) but lower faithfulness/correctness and extra retrieval cost, so it loses on the composite. All settings had Hit@k = 1.0; negative refusal accuracy was 0.6667 for all settings (one of three unanswerable questions failed to refuse consistently).

**Run caveats**:
- The live run used deterministic lexical generation metrics (`--no-judge`) because the free-tier Groq key hit its 100 requests/day limit when attempting the full 276-call LLM-judge grid. `run_experiments.py` defaults to the Groq LLM judge when quota is available; the lexical fallback is the same deterministic scorer defined in Decision 019.
- To stay within per-model free-tier quotas during that run, the 23 queries were partitioned across three available Groq models (8/8/7 queries) with each query consistently assigned to the same model across all six settings (paired design). Retrieval metrics do not depend on generation model; generation metric comparisons remain paired across settings.
- Chunk sizes are measured in characters (consistent with the existing chunker), not tokens. Overlap was fixed at 50 characters; changing overlap is left for a future experiment.
- Reranking was not added in Milestone 8. It requires a separate decision/implementation step.

---

## Decision 022 — Milestone 8 Follow-up: Optional Cross-Encoder Reranking

**Date**: 2026-12-23
**Status**: Accepted

**Context**: After the Milestone 8 parameter sweep, reranking was explicitly deferred pending approval. It was then requested as the next step. The spec calls for an optional cross-encoder reranker after FAISS retrieval, compared against the FAISS-only baseline, without adding new dependencies.

**Decision**: Add `backend/app/reranking/` with `CrossEncoderReranker`, which lazy-loads `sentence-transformers`' `CrossEncoder` using `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers is already a dependency; this downloads model weights on first use). Extend `Retriever` with optional `reranker` and `rerank_candidate_k` (default 10): when a reranker is supplied, FAISS fetches `max(rerank_candidate_k, top_k)` candidates and the cross-encoder reorders them down to `top_k`, preserving the original FAISS score in `metadata["retrieval_score"]`. Without a reranker, retrieval behavior is unchanged. Add `backend/run_reranking_experiment.py`, which compares `rerank=False/True` across the same `chunk_size` in `[300, 500, 800]` × `top_k` in `[3, 5]` grid, rebuilding a temporary index per chunk size, remapping gold chunk IDs as in Decision 021, saving full results to `evaluation/reranking.json`, and printing one table plus deltas and the best setting.

**Results** (23 examples: 20 answerable, 3 unanswerable; candidate pool 10; retrieval metrics only):

| chunk_size | top_k | rerank | Hit@k | Recall@k | MRR | Faithfulness | Answer correctness | Negative refusal accuracy |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 300 | 3 | no | 1.0000 | 0.5192 | 0.9167 | n/a | n/a | n/a |
| 300 | 3 | yes | 1.0000 | 0.5158 | 1.0000 | n/a | n/a | n/a |
| 300 | 5 | no | 1.0000 | 0.6275 | 0.9167 | n/a | n/a | n/a |
| 300 | 5 | yes | 1.0000 | 0.6208 | 1.0000 | n/a | n/a | n/a |
| 500 | 3 | no | 1.0000 | 0.5375 | 0.9500 | n/a | n/a | n/a |
| 500 | 3 | yes | 1.0000 | 0.5292 | 1.0000 | n/a | n/a | n/a |
| 500 | 5 | no | 1.0000 | 0.6000 | 0.9500 | n/a | n/a | n/a |
| 500 | 5 | yes | 1.0000 | 0.6458 | 1.0000 | n/a | n/a | n/a |
| 800 | 3 | no | 1.0000 | 0.8750 | 0.9167 | n/a | n/a | n/a |
| 800 | 3 | yes | 1.0000 | 0.8750 | 0.9750 | n/a | n/a | n/a |
| 800 | 5 | no | 1.0000 | 0.9000 | 0.9167 | n/a | n/a | n/a |
| 800 | 5 | yes | 1.0000 | 0.9500 | 0.9750 | n/a | n/a | n/a |

**Findings and chosen settings**:
- Reranking improves MRR in all 6 baseline settings and raises the equal-weight retrieval composite (mean of Hit@k, Recall@k, MRR) in all 6: 300/3 `0.8119→0.8386`, 300/5 `0.8481→0.8736`, 500/3 `0.8292→0.8431`, 500/5 `0.8500→0.8819`, 800/3 `0.9306→0.9500`, 800/5 `0.9389→0.9750`.
- Recall@k dips slightly in three small-chunk settings because reordering can push a gold chunk out of a tiny top_k; at 800/5 it improves `0.9000→0.9500`, and at 800/3 it is unchanged.
- The best retrieval-only setting is `chunk_size=800`, `top_k=5`, `rerank=True` (Hit@5 `1.0000`, Recall@5 `0.9500`, MRR `0.9750`, composite `0.9750`). For the Decision 021 generation-selected configuration `chunk_size=800`, `top_k=3`, enabling reranking lifts MRR `0.9167→0.9750` with Recall unchanged at `0.8750`.
- Reranking is kept optional (`Retriever(reranker=None)` by default) because cross-encoder scoring adds latency and downloads model weights on first use. Experiments opt in explicitly; callers can enable it per request.

**Run caveats**:
- The live run used `--skip-generation` (retrieval-only) because the free-tier Groq key's per-model daily request limit was exhausted; generation metrics are therefore `n/a`. `run_reranking_experiment.py` runs the full evaluation by default when quota is available.
- No new dependency was added: `sentence-transformers` already provides `CrossEncoder`. The reranker model weights (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~90 MB) are downloaded and cached locally on first use.
- Candidate pool size was fixed at 10; tuning `rerank_candidate_k` is left for a future experiment.

---

*New decisions will be appended as milestones progress.*



