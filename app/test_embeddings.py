from app.embeddings import generate_embedding

text = "Azure Kubernetes Service manages containerized applications."

vector = generate_embedding(text)

print("Embedding generated successfully!")
print("Vector dimensions:", len(vector))
print("First five values:", vector[:5])
