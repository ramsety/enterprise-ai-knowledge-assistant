"""
RAG Evaluation Dataset

Defines benchmark questions and their expected relevant
document pages for retrieval evaluation.
"""

EVALUATION_DATASET = [
    {
        "id": "RAG-001",
        "question": "What is the difference between HPA and cluster autoscaler?",
        "relevant_pages": [3],
        "category": "autoscaling"
    },
    {
        "id": "RAG-002",
        "question": "How does Azure Kubernetes Service work?",
        "relevant_pages": [1, 2],
        "category": "architecture"
    },
    {
        "id": "RAG-003",
        "question": "How does AKS networking work?",
        "relevant_pages": [3],
        "category": "networking"
    },
    {
        "id": "RAG-004",
        "question": "How can Kubernetes applications scale?",
        "relevant_pages": [3],
        "category": "autoscaling"
    },
    {
        "id": "RAG-005",
        "question": "What is the weather in Paris?",
        "relevant_pages": [],
        "category": "out_of_scope"
    }
]

