from app.rag_pipeline import ask_question


# Structured RAG evaluation dataset
evaluation_cases = [
    {
        "id": "RAG-001",
        "question": "What is the difference between HPA and cluster autoscaler?",
        "expected_keywords": [
            "pod replicas",
            "nodes",
            "capacity"
        ],
        "expected_source_pages": [3],
        "should_answer": True
    },
    {
        "id": "RAG-002",
        "question": "How does Azure Kubernetes Service work?",
        "expected_keywords": [
            "control plane",
            "node pools",
            "workloads"
        ],
        "expected_source_pages": [1, 2],
        "should_answer": True
    },
    {
        "id": "RAG-003",
        "question": "How does AKS networking work?",
        "expected_keywords": [
            "virtual network",
            "subnets",
            "network security groups"
        ],
        "expected_source_pages": [3],
        "should_answer": True
    },
    {
        "id": "RAG-004",
        "question": "How can Kubernetes applications scale?",
        "expected_keywords": [
            "horizontal pod autoscaler",
            "cluster autoscaler",
            "replicas"
        ],
        "expected_source_pages": [3],
        "should_answer": True
    },
    {
        "id": "RAG-005",
        "question": "What is the weather in Paris?",
        "expected_keywords": [],
        "expected_source_pages": [],
        "should_answer": False
    }
]


def evaluate_answer(answer: str, expected_keywords: list[str]) -> dict:
    """Check whether expected keywords appear in the answer."""

    normalized_answer = answer.lower()

    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in normalized_answer
    ]

    missing_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() not in normalized_answer
    ]

    if not expected_keywords:
        keyword_score = 1.0
    else:
        keyword_score = (
            len(matched_keywords) / len(expected_keywords)
        )

    return {
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "keyword_score": keyword_score
    }


def run_evaluation():
    """Run the RAG evaluation test suite."""

    passed = 0
    failed = 0

    print("\n" + "=" * 75)
    print("ENTERPRISE AI ASSISTANT - RAG EVALUATION")
    print("=" * 75)

    for case in evaluation_cases:

        print("\n" + "-" * 75)
        print(f"TEST ID: {case['id']}")
        print(f"QUESTION: {case['question']}")
        print("-" * 75)

        try:
            result = ask_question(case["question"])

            answer = result["answer"]
            sources = result["sources"]

            has_answer = bool(sources)

            answer_evaluation = evaluate_answer(
                answer,
                case["expected_keywords"]
            )

            expected_answer_behavior = (
                has_answer == case["should_answer"]
            )

            source_pages = {
                source["page"]
                for source in sources
            }

            expected_pages = set(
                case["expected_source_pages"]
            )

            source_coverage = (
                not expected_pages
                or bool(source_pages.intersection(expected_pages))
            )

            keyword_pass = (
                answer_evaluation["keyword_score"] >= 0.60
            )

            test_passed = (
                expected_answer_behavior
                and source_coverage
                and keyword_pass
            )

            print("\nAI ANSWER:")
            print(answer)

            print("\nSOURCE REFERENCES:")

            if sources:
                for source in sources:
                    print(
                        f"- {source['source']} | Page {source['page']}"
                    )
            else:
                print("No relevant sources found.")

            print("\nEVALUATION:")
            print(
                "Expected behavior:",
                "PASS" if expected_answer_behavior else "FAIL"
            )
            print(
                "Source coverage:",
                "PASS" if source_coverage else "FAIL"
            )
            print(
                f"Keyword score: "
                f"{answer_evaluation['keyword_score']:.0%}"
            )

            if answer_evaluation["missing_keywords"]:
                print(
                    "Missing keywords:",
                    answer_evaluation["missing_keywords"]
                )

            if test_passed:
                print("\nRESULT: PASS")
                passed += 1
            else:
                print("\nRESULT: FAIL")
                failed += 1

        except Exception as error:
            print("\nRESULT: ERROR")
            print(error)
            failed += 1

    total = passed + failed

    print("\n" + "=" * 75)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 75)
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if total:
        print(f"Pass rate: {(passed / total) * 100:.1f}%")

    print("=" * 75)


if __name__ == "__main__":
    run_evaluation()
