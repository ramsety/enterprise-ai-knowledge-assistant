"""
RAG Retrieval Evaluation Metrics

Implements:
- Precision@K
- Precision@Returned
- Recall@K
- Reciprocal Rank
- Mean Reciprocal Rank (MRR)
"""


def precision_at_k(
    retrieved_pages: list[int],
    relevant_pages: list[int],
    k: int = 5
) -> float:
    """
    Calculate Precision@K.

    Measures relevant results among the first K positions.
    Uses K as the denominator, even if fewer results exist.
    """

    if k <= 0:
        raise ValueError("K must be positive.")

    if not relevant_pages:
        return 0.0

    retrieved = retrieved_pages[:k]

    relevant_count = sum(
        1 for page in retrieved
        if page in relevant_pages
    )

    return relevant_count / k


def precision_at_returned(
    retrieved_pages: list[int],
    relevant_pages: list[int]
) -> float:
    """
    Calculate precision using the actual number of
    unique pages returned.
    """

    retrieved = list(dict.fromkeys(retrieved_pages))

    if not retrieved or not relevant_pages:
        return 0.0

    relevant_count = sum(
        1 for page in retrieved
        if page in relevant_pages
    )

    return relevant_count / len(retrieved)


def recall_at_k(
    retrieved_pages: list[int],
    relevant_pages: list[int],
    k: int = 5
) -> float:
    """
    Calculate Recall@K.

    Measures the proportion of unique relevant pages
    retrieved within the first K results.
    """

    if k <= 0:
        raise ValueError("K must be positive.")

    relevant = set(relevant_pages)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_pages[:k])

    relevant_count = len(retrieved.intersection(relevant))

    return relevant_count / len(relevant)


def reciprocal_rank(
    retrieved_pages: list[int],
    relevant_pages: list[int]
) -> float:
    """
    Calculate Reciprocal Rank.

    Returns the reciprocal position of the first
    relevant result.
    """

    relevant = set(relevant_pages)

    if not relevant:
        return 0.0

    seen_pages = set()
    unique_rank = 0

    for page in retrieved_pages:

        if page in seen_pages:
            continue

        seen_pages.add(page)
        unique_rank += 1

        if page in relevant:
            return 1.0 / unique_rank

    return 0.0


def mean_reciprocal_rank(
    reciprocal_ranks: list[float]
) -> float:
    """Calculate Mean Reciprocal Rank."""

    if not reciprocal_ranks:
        return 0.0

    return sum(reciprocal_ranks) / len(reciprocal_ranks)
