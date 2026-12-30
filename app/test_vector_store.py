from app.vector_store import search_documents

question = "What is the difference between HPA and cluster autoscaler?"

print("\nTesting document retrieval...")
print("Question:", question)

results = search_documents(question, top_k=5)

documents = results.get("documents", [[]])[0]
metadatas = results.get("metadatas", [[]])[0]
distances = results.get("distances", [[]])[0]

print("\nRetrieved chunks:", len(documents))

for index, (document, metadata, distance) in enumerate(
    zip(documents, metadatas, distances),
    start=1
):
    print("\n" + "=" * 60)
    print("RESULT:", index)
    print("SOURCE:", metadata.get("source"))
    print("PAGE:", metadata.get("page"))
    print("DISTANCE:", distance)
    print("CONTENT:", document[:400])

print("\nRetrieval test completed.")
