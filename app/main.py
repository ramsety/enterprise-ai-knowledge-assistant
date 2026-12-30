from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from app.rag_pipeline import ask_question
from app.document_loader import load_pdf
from app.chunker import chunk_documents
from app.vector_store import (
    store_chunks,
    list_documents,
    delete_document
)

app = FastAPI(
    title="Enterprise AI Knowledge Assistant",
    description="Enterprise RAG-powered knowledge assistant",
    version="1.0.0"
)

UPLOAD_DIR = Path("data/documents")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Assistant is running!",
        "status": "healthy"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/ask")
def ask(request: QuestionRequest):
    try:
        return ask_question(request.question)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to process your question."
        ) from error


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    original_filename = Path(file.filename).name
    document_id = str(uuid.uuid4())

    stored_filename = f"{document_id}_{original_filename}"
    file_path = UPLOAD_DIR / stored_filename

    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        documents = load_pdf(str(file_path))

        for document in documents:
            document["source"] = original_filename

        chunks = chunk_documents(documents)

        stored_count = store_chunks(
            chunks,
            document_id=document_id
        )

        if stored_count == 0:
            raise ValueError("No document chunks were stored.")

        return {
            "message": "PDF uploaded and processed successfully.",
            "document_id": document_id,
            "filename": original_filename,
            "pages_processed": len(documents),
            "chunks_created": len(chunks),
            "chunks_stored": stored_count
        }

    except ValueError as error:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Unable to process the uploaded PDF."
        ) from error

    finally:
        await file.close()


@app.get("/documents")
def get_documents():
    return {
        "documents": list_documents()
    }


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    deleted_count = delete_document(document_id)

    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    # Remove the corresponding uploaded PDF.
    for file_path in UPLOAD_DIR.glob(f"{document_id}_*"):
        file_path.unlink(missing_ok=True)

    return {
        "message": "Document deleted successfully.",
        "document_id": document_id,
        "chunks_deleted": deleted_count
    }
