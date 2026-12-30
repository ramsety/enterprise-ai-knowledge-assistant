import ollama

EMBEDDING_MODEL = "nomic-embed-text"


def generate_embedding(text: str) -> list[float]:
    """Generate a vector embedding for the supplied text."""

    if not text.strip():
        raise ValueError("Cannot embed empty text.")

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response["embeddings"][0]
