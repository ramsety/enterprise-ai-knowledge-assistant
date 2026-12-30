import uuid
import chromadb

from app.embeddings import generate_embedding


# Initialize persistent ChromaDB storage
client = chromadb.PersistentClient(
    path="data/chroma"
)

collection = client.get_or_create_collection(
    name="enterprise_knowledge"
)


def store_chunks(
    chunks: list[dict],
    document_id: str | None = None
) -> int:
    """Store document chunks using unique document IDs."""

    if not chunks:
        return 0

    if document_id is None:
        document_id = str(uuid.uuid4())

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for index, chunk in enumerate(chunks):
        text = chunk["text"].strip()

        if not text:
            continue

        ids.append(
            f"{document_id}_page_{chunk['page']}_chunk_{index}"
        )

        embeddings.append(
            generate_embedding(text)
        )

        documents.append(text)

        metadatas.append({
            "document_id": document_id,
            "source": chunk["source"],
            "page": chunk["page"]
        })

    if ids:
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    return len(ids)


def search_documents(query: str, top_k: int = 3) -> dict:
    """Retrieve relevant document chunks."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    total_chunks = collection.count()

    if total_chunks == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    query_embedding = generate_embedding(query)

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks)
    )


def list_documents() -> list[dict]:
    """List unique documents stored in the knowledge base."""

    results = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in results.get("metadatas", []):
        if not metadata:
            continue

        document_id = metadata.get("document_id")

        if not document_id:
            continue

        documents[document_id] = {
            "document_id": document_id,
            "filename": metadata.get("source", "Unknown")
        }

    return list(documents.values())


def delete_document(document_id: str) -> int:
    """Delete all chunks belonging to a document."""

    results = collection.get(
        where={"document_id": document_id},
        include=[]
    )

    ids = results.get("ids", [])

    if ids:
        collection.delete(ids=ids)

    return len(ids)


def inspect_collection() -> dict:
    """Inspect all records currently stored in ChromaDB."""

    results = collection.get(
        include=["metadatas"]
    )

    records = []

    for record_id, metadata in zip(
        results["ids"],
        results["metadatas"]
    ):
        records.append({
            "id": record_id,
            "metadata": metadata
        })

    return {
        "total_chunks": collection.count(),
        "records": records
    }
    
    
def delete_legacy_records() -> int:
    """Delete old records that do not have a document_id."""

    results = collection.get(
        include=["metadatas"]
    )

    legacy_ids = []

    for record_id, metadata in zip(
        results["ids"],
        results["metadatas"]
    ):
        if not metadata or not metadata.get("document_id"):
            legacy_ids.append(record_id)

    if legacy_ids:
        collection.delete(ids=legacy_ids)

    return len(legacy_ids)
