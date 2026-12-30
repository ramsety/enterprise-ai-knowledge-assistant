"""
Enterprise AI Assistant - RAG Evaluation Runner

Evaluates actual ChromaDB retrieval using:
- Precision@5
- Precision@Returned
- Recall@5
- Reciprocal Rank
- Mean Reciprocal Rank (MRR)
- Out-of-scope rejection
"""

from app.evaluation.dataset import EVALUATION_DATASET

from app.evaluation.metrics import (
    precision_at_k,
    precision_at_returned,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)

from app.rag_pipeline import ask_question, MAX_DISTANCE
from app.vector_store import search_documents


K = 5
CANDIDATE_CHUNKS = 15


def retrieve_unique_pages(question: str) -> list[int]:
    """Retrieve relevant pages and remove duplicate page numbers."""

    results = search_documents(
        question,
        top_k=CANDIDATE_CHUNKS
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_pages = []
    seen_pages = set()

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):
        if not document or not metadata:
            continue

        if distance is None or distance > MAX_DISTANCE:
            continue

        page = metadata.get("page")

        if page is None or page in seen_pages:
            continue

        seen_pages.add(page)
        retrieved_pages.append(page)

    return retrieved_pages


def run_evaluation():
    """Run the complete RAG retrieval evaluation."""

    precision_scores = []
    returned_precision_scores = []
    recall_scores = []
    reciprocal_ranks = []

    out_of_scope_passed = 0
    out_of_scope_total = 0

    print("\n" + "=" * 75)
    print("ENTERPRISE AI ASSISTANT - RETRIEVAL EVALUATION")
    print("=" * 75)

    for case in EVALUATION_DATASET:

        print("\n" + "-" * 75)
        print("TEST:", case["id"])
        print("QUESTION:", case["question"])
        print("CATEGORY:", case["category"])

        # Evaluate unsupported questions separately.
        if case["category"] == "out_of_scope":

            out_of_scope_total += 1

            try:
                answer = ask_question(case["question"])
                rejected = not answer["sources"]

                if rejected:
                    out_of_scope_passed += 1
                    print("OUT-OF-SCOPE REJECTION: PASS")
                else:
                    print("OUT-OF-SCOPE REJECTION: FAIL")

            except Exception as error:
                print("OUT-OF-SCOPE TEST ERROR:", error)

            continue

        # Retrieve unique pages from ChromaDB.
        retrieved_pages = retrieve_unique_pages(
            case["question"]
        )

        relevant_pages = case["relevant_pages"]

        # Calculate retrieval metrics.
        precision = precision_at_k(
            retrieved_pages,
            relevant_pages,
            K
        )

        returned_precision = precision_at_returned(
            retrieved_pages,
            relevant_pages
        )

        recall = recall_at_k(
            retrieved_pages,
            relevant_pages,
            K
        )

        rr = reciprocal_rank(
            retrieved_pages,
            relevant_pages
        )

        # Store metrics for aggregate evaluation.
        precision_scores.append(precision)
        returned_precision_scores.append(returned_precision)
        recall_scores.append(recall)
        reciprocal_ranks.append(rr)

        # Display individual test results.
        print("\nRETRIEVAL RESULTS:")
        print("EXPECTED PAGES:", relevant_pages)
        print("RETRIEVED PAGES:", retrieved_pages)
        print("UNIQUE PAGES RETURNED:", len(retrieved_pages))

        relevant_found = len(
            set(retrieved_pages).intersection(relevant_pages)
        )

        print("RELEVANT PAGES FOUND:", relevant_found)

        print("\nMETRICS:")
        print(f"PRECISION@{K}: {precision:.3f}")
        print(f"PRECISION@RETURNED: {returned_precision:.3f}")
        print(f"RECALL@{K}: {recall:.3f}")
        print(f"RECIPROCAL RANK: {rr:.3f}")

    # Calculate aggregate metrics.
    print("\n" + "=" * 75)
    print("FINAL RETRIEVAL EVALUATION")
    print("=" * 75)

    if precision_scores:

        mean_precision = (
            sum(precision_scores) / len(precision_scores)
        )

        mean_returned_precision = (
            sum(returned_precision_scores)
            / len(returned_precision_scores)
        )

        mean_recall = (
            sum(recall_scores) / len(recall_scores)
        )

        mrr = mean_reciprocal_rank(reciprocal_ranks)

        print(f"Mean Precision@{K}: {mean_precision:.3f}")
        print(
            f"Mean Precision@Returned: "
            f"{mean_returned_precision:.3f}"
        )
        print(f"Mean Recall@{K}: {mean_recall:.3f}")
        print(f"Mean Reciprocal Rank (MRR): {mrr:.3f}")

    print(
        f"Out-of-scope rejection: "
        f"{out_of_scope_passed}/{out_of_scope_total}"
    )

    print("=" * 75)


if __name__ == "__main__":
    run_evaluation()
