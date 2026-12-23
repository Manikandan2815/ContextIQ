"""
Manual Generation Demo Script — ContextIQ (Milestone 6)

Loads the saved FAISS index from backend/data/index/, retrieves top-k chunks
for 3 sample questions (2 answerable from your documents, 1 not in your
documents), calls Groq to generate grounded answers, and prints the answers
along with their source citations.

Usage:
    cd backend
    python run_generation_demo.py
"""

from pathlib import Path
import sys

from app.embeddings import EmbeddingGenerator, FAISSIndex
from app.generation import generate_answer
from app.retrieval import Retriever


INDEX_DIR = Path(__file__).resolve().parent / "data" / "index"

# Update these 3 questions to match the documents stored in your FAISS index:
# - First 2 questions should be answerable from your indexed documents.
# - Third question should NOT be present in your documents (tests "I don't know").
QUESTIONS = [
    "What is the main topic or purpose described in the documents?",
    "What key methods, tools, or findings are mentioned in the documents?",
    "Who won the 2022 FIFA World Cup and what was the final score?",
]


def print_result(question: str, result: dict) -> None:
    """Print a question, its generated answer, grounded flag, and citations."""
    print("=" * 70)
    print(f"Question : {question}")
    print(f"Grounded : {result['grounded']}")
    print(f"Answer   :\n{result['answer']}\n")

    if result["citations"]:
        print("Citations:")
        for cite in result["citations"]:
            snippet = cite["chunk_text"].replace("\n", " ")[:120]
            print(
                f"  [{cite['number']}] {cite['file_name']} (Page {cite['page']}) "
                f"-> \"{snippet}...\""
            )
    else:
        print("Citations: None")


def main() -> int:
    """Load the saved FAISS index and run 3 RAG queries end-to-end."""
    if not (INDEX_DIR / "index.faiss").exists():
        print(
            f"No saved FAISS index found at {INDEX_DIR}.\n"
            "Please build and save an index to backend/data/index/ first."
        )
        return 1

    print(f"Loading FAISS index from: {INDEX_DIR}")
    index = FAISSIndex()
    index.load(INDEX_DIR)
    print(f"Loaded {index.total_vectors} indexed chunks.\n")

    embedder = EmbeddingGenerator()
    retriever = Retriever(index=index, embedder=embedder, default_top_k=4)

    for question in QUESTIONS:
        chunks = retriever.retrieve(question)
        result = generate_answer(question, chunks)
        print_result(question, result)

    return 0


if __name__ == "__main__":
    sys.exit(main())
