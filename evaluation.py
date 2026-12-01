from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)


class RAGEvaluator:

    def __init__(self):

        self.client = AsyncOpenAI()

        self.evaluator_llm = llm_factory(
            model="gpt-4.1-mini",
            client=self.client,
            max_tokens=4096
        )

        self.evaluator_embeddings = embedding_factory(
            provider="openai",
            model="text-embedding-3-small",
            client=self.client
        )

        self.faithfulness = Faithfulness(
            llm=self.evaluator_llm
        )

        self.relevancy = AnswerRelevancy(
            llm=self.evaluator_llm,
            embeddings=self.evaluator_embeddings
        )

        self.precision = ContextPrecision(
            llm=self.evaluator_llm
        )

        self.recall = ContextRecall(
            llm=self.evaluator_llm
        )

    async def evaluate(self, result, reference):

        faithfulness_score = await self.faithfulness.ascore(
            user_input=result["user_input"],
            response=result["response"],
            retrieved_contexts=result["retrieved_contexts"]
        )

        relevancy_score = await self.relevancy.ascore(
            user_input=result["user_input"],
            response=result["response"]
        )

        precision_score = await self.precision.ascore(
            user_input=result["user_input"],
            retrieved_contexts=result["retrieved_contexts"],
            reference=reference
        )

        recall_score = await self.recall.ascore(
            user_input=result["user_input"],
            retrieved_contexts=result["retrieved_contexts"],
            reference=reference
        )

        return {
            "faithfulness": faithfulness_score.value,
            "answer_relevancy": relevancy_score.value,
            "context_precision": precision_score.value,
            "context_recall": recall_score.value
        }