from app.document_loader import load_pdf
from app.chunker import chunk_documents

pdf_path = "data/documents/sample.pdf"

documents = load_pdf(pdf_path)
chunks = chunk_documents(documents)

print("PDF pages extracted:", len(documents))
print("Total chunks created:", len(chunks))

for index, chunk in enumerate(chunks[:3], start=1):
    print(f"\nChunk {index}")
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Content:", chunk["text"][:150])


