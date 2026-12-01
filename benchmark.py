import asyncio
import csv
from statistics import mean
from time import perf_counter

from main import (
    llm,
    embeddings,
    load_db,
    create_retriever,
    answer_question,
    advanced_answer_question
)

from evaluation import RAGEvaluator


test_cases = [
    {
        "question": "What is Self-RAG?",
        "reference": "Self-RAG retrieves information on demand and uses reflection tokens to evaluate its generated responses."
    },
    {
        "question": "What are the two types of memory used in the original RAG architecture?",
        "reference": "RAG combines parametric memory from a pretrained sequence-to-sequence model with non-parametric memory from a dense Wikipedia index."
    },
    {
        "question": "What is the purpose of query rewriting in RAG?",
        "reference": "Query rewriting adapts the search query to better match the information needed during retrieval."
    },
    {
        "question": "What is the purpose of Ragas?",
        "reference": "Ragas is a framework for evaluating retrieval quality, faithfulness and generation quality in RAG systems."
    }
]


async def benchmark():

    database = load_db(embeddings)
    retriever = create_retriever(database)
    evaluator = RAGEvaluator()

    results = []

    for test in test_cases:

        question = test["question"]
        reference = test["reference"]

        pipelines = {
            "basic": lambda: answer_question(llm, question, retriever),
            "advanced": lambda: advanced_answer_question(llm, question, database)
        }

        for name, pipeline in pipelines.items():

            start = perf_counter()
            answer = pipeline()
            latency = perf_counter() - start

            scores = await evaluator.evaluate(answer, reference)

            results.append({
                "pipeline": name,
                "question": question,
                **scores,
                "latency": latency
            })

            print(name, question)
            print(scores)
            print(f"Latency: {latency:.2f}s\n")

    with open("benchmark_results.csv", "w",
              newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "latency"
    ]

    print("\nFINAL RESULTS")

    for metric in metrics:

        basic = mean(
            r[metric] for r in results
            if r["pipeline"] == "basic"
        )

        advanced = mean(
            r[metric] for r in results
            if r["pipeline"] == "advanced"
        )

        print(f"{metric}: Basic={basic:.4f} | Advanced={advanced:.4f}")


if __name__ == "__main__":
    asyncio.run(benchmark())