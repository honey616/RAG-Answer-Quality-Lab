
"""Retrieve relevant document chunks from the project's FAISS index."""

from pathlib import Path
import pickle
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDEX_PATH = PROJECT_ROOT / "models" / "faiss_index" / "index.faiss"
CHUNKS_PATH = PROJECT_ROOT / "models" / "faiss_index" / "chunks.pkl"

EMBEDDING_MODEL_NAME = (
    r"C:\Users\Honey Upadhyay\.cache\huggingface\hub"
    r"\models--sentence-transformers--all-MiniLM-L6-v2"
    r"\snapshots\1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)


# ---------------------------------------------------------
# Load resources
# ---------------------------------------------------------

if not INDEX_PATH.is_file():
    raise FileNotFoundError(f"FAISS index not found: {INDEX_PATH}")

if not CHUNKS_PATH.is_file():
    raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")

if not Path(EMBEDDING_MODEL_NAME).is_dir():
    raise FileNotFoundError(
        f"Embedding model not found: {EMBEDDING_MODEL_NAME}"
    )

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    local_files_only=True
)

index = faiss.read_index(str(INDEX_PATH))

with CHUNKS_PATH.open("rb") as file:
    chunks: list[dict[str, Any]] = pickle.load(file)


# ---------------------------------------------------------
# Validate resources
# ---------------------------------------------------------

if index.ntotal == 0:
    raise ValueError("FAISS index is empty.")

if len(chunks) != index.ntotal:
    raise ValueError(
        f"Index contains {index.ntotal} vectors but "
        f"chunks.pkl contains {len(chunks)} chunks."
    )

embedding_dimension = embedding_model.get_embedding_dimension()

if embedding_dimension != index.d:
    raise ValueError(
        f"Embedding dimension mismatch: model={embedding_dimension}, "
        f"index={index.d}."
    )


# ---------------------------------------------------------
# Retrieval function
# ---------------------------------------------------------

def retrieve_documents(question: str, k: int = 5) -> dict:
    """
    Retrieve the top-k relevant document chunks.

    Returns:
        context: Combined retrieved text.
        sources: Retrieved source filenames.
        distances: FAISS distances.
        chunks: Retrieved chunk details.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    k = min(k, index.ntotal)

    # Convert question into an embedding
    query_embedding = embedding_model.encode(
        [question.strip()],
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if query_embedding.shape != (1, index.d):
        raise ValueError(
            f"Invalid embedding shape: {query_embedding.shape}"
        )

    # Search FAISS index
    distances, indices = index.search(query_embedding, k)

    retrieved_chunks = []
    context_parts = []
    sources = []

    for distance, chunk_index in zip(distances[0], indices[0]):

        if chunk_index < 0:
            continue

        chunk = chunks[int(chunk_index)]

        text = str(chunk.get("text", "")).strip()
        source = str(chunk.get("file_name", "Unknown source"))

        if not text:
            continue

        retrieved_chunks.append({
            "file_name": source,
            "text": text,
            "distance": float(distance)
        })

        context_parts.append(
            f"Source: {source}\n{text}"
        )

        sources.append(source)

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "distances": [
            item["distance"] for item in retrieved_chunks
        ],
        "chunks": retrieved_chunks
    }


# ---------------------------------------------------------
# Manual retrieval testing
# ---------------------------------------------------------

if __name__ == "__main__":

    print("RAG Document Retrieval")
    print("-" * 60)

    while True:

        question = input(
            "\nEnter your question (or type exit): "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            print("Retrieval stopped.")
            break

        try:
            result = retrieve_documents(question, k=5)

            if not result["chunks"]:
                print("\nNo relevant chunks retrieved.")
                continue

            print("\nRetrieved Results:\n")

            for position, item in enumerate(
                result["chunks"], start=1
            ):

                print(f"Result {position}")
                print(f"Source: {item['file_name']}")
                print(f"Distance: {item['distance']:.4f}")
                print("\nText:")
                print(item["text"])
                print("-" * 60)

        except Exception as error:
            print(f"\nRetrieval error: {error}")
