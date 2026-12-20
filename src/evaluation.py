"""Evaluate retrieval and answer similarity for the RAG knowledge base.

Note: TF-IDF cosine similarity values below are similarity proxies. They are
not proof of factual correctness or faithfulness. Retrieval Hit@3 is measured
against the expected_source column in evaluation/test_questions.csv.
"""

from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.rag_pipeline import generate_answer
from src.retrieval import retrieve_documents


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "evaluation" / "test_questions.csv"
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "evaluation_results.csv"
TOP_K = 3


def text_similarity(text_a: str, text_b: str) -> float:
    """Return TF-IDF cosine similarity (a text-overlap proxy)."""
    text_a = str(text_a or "").strip()
    text_b = str(text_b or "").strip()
    if not text_a or not text_b:
        return 0.0

    try:
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([text_a, text_b])
        return float(cosine_similarity(vectors[0], vectors[1])[0][0])
    except ValueError:
        # For example, both texts may contain no usable tokens.
        return 0.0


def normalize_source_name(source_name: str) -> str:
    """Normalize a source filename for reliable expected-source matching."""
    name = Path(str(source_name or "")).name.strip().lower()
    return re.sub(r"\s+", "", name)


def calculate_retrieval_hit_at_k(expected_source: str, retrieved_sources: list[str]) -> int | None:
    """Return 1 if expected_source appears in top-k sources, else 0.

    Return None when the test row has no expected_source value.
    """
    if pd.isna(expected_source) or not str(expected_source).strip():
        return None

    expected = normalize_source_name(expected_source)
    retrieved = {normalize_source_name(source) for source in retrieved_sources}
    return int(expected in retrieved)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Test questions file not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    required_columns = {"question", "expected_answer"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

    if "expected_source" not in df.columns:
        print("WARNING: expected_source column is missing; Hit@3 cannot be calculated.")
        df["expected_source"] = pd.NA

    results = []

    for row_number, row in df.iterrows():
        question = str(row["question"]).strip()
        expected_answer = str(row["expected_answer"]).strip()
        expected_source = row["expected_source"]

        print(f"\n[{row_number + 1}/{len(df)}] Question: {question}")

        # Retrieve once, then pass this exact context to the answer generator.
        retrieval = retrieve_documents(question, k=TOP_K)
        context = retrieval["context"]
        sources = retrieval["sources"]

        actual_answer = generate_answer(question, context=context)

        hit_at_3 = calculate_retrieval_hit_at_k(expected_source, sources)
        faithfulness_similarity = text_similarity(actual_answer, context)
        answer_similarity = text_similarity(expected_answer, actual_answer)

        results.append(
            {
                "question": question,
                "expected_answer": expected_answer,
                "actual_answer": actual_answer,
                "expected_source": "" if pd.isna(expected_source) else expected_source,
                "retrieved_sources": ", ".join(sources),
                "retrieval_hit_at_3": hit_at_3,
                "faithfulness_similarity_proxy": round(faithfulness_similarity, 3),
                "answer_similarity_proxy": round(answer_similarity, 3),
            }
        )

        print("Retrieved sources:", ", ".join(sources) if sources else "None")
        print("Retrieval Hit@3:", "N/A" if hit_at_3 is None else hit_at_3)
        print("Faithfulness similarity proxy:", round(faithfulness_similarity, 3))
        print("Answer similarity proxy:", round(answer_similarity, 3))

    results_df = pd.DataFrame(results)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nEvaluation completed.")
    print("Results saved to:", OUTPUT_PATH)
    print("\nAverage scores:")

    if results_df["retrieval_hit_at_3"].notna().any():
        print(
            "Retrieval Hit@3:",
            round(results_df["retrieval_hit_at_3"].dropna().mean(), 3),
        )
    else:
        print("Retrieval Hit@3: N/A (expected_source values are missing)")

    print(
        "Faithfulness similarity proxy:",
        round(results_df["faithfulness_similarity_proxy"].mean(), 3),
    )
    print(
        "Answer similarity proxy:",
        round(results_df["answer_similarity_proxy"].mean(), 3),
    )


if __name__ == "__main__":
    main()
