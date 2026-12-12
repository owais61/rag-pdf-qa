"""Measure the quality of the final ANSWERS. Calls your LLM, so it needs an API key.

    python -m eval.answers --limit 20

correct   - the answer contains the key fact, according to an LLM judge
faithful  - every claim in the answer is supported by the retrieved text
The judge is an LLM too, so spot-check the failures it prints before quoting the numbers.
"""

import argparse
import json
import tempfile
import time

from src.generator import build_context, generate_answer, get_llm
from src.ingestion import load_pdf, split_documents
from src.retriever import HybridRetriever
from src.vectorstore import VectorStoreManager

JUDGE_PROMPT = (
    "You grade a question answering system. Reply with JSON only, like "
    '{"correct": true, "faithful": true}. "correct": the answer states the expected fact. '
    '"faithful": every claim in the answer is supported by the context.'
)


def parse_verdict(text):
    """Return the judge's verdict, or None if it did not reply with usable JSON."""
    try:
        data = json.loads(text[text.index("{") : text.rindex("}") + 1])
        return {"correct": bool(data["correct"]), "faithful": bool(data["faithful"])}
    except (ValueError, KeyError, TypeError):
        return None


def evaluate_answers(retriever, llm, questions, top_k=4, pause=0.0):
    rows = []
    for item in questions:
        chunks = retriever.retrieve(item["question"], top_k=top_k)["chunks"]
        answer = generate_answer(item["question"], chunks, llm)["answer"]
        reply = llm.invoke(
            [
                ("system", JUDGE_PROMPT),
                (
                    "human",
                    f"Question: {item['question']}\\nExpected fact: {item['answer_contains']}\\n"
                    f"Answer: {answer}\\nContext:\\n{build_context(chunks)}",
                ),
            ]
        )
        rows.append({**item, "answer": answer, "verdict": parse_verdict(str(reply.content))})
        time.sleep(pause)  # free API tiers limit requests per minute
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate answer quality.")
    parser.add_argument("--pdf", default="eval/data/handbook.pdf")
    parser.add_argument("--questions", default="eval/data/handbook_questions.json")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between questions")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)[: args.limit]

    from src.service import load_embedder, load_reranker

    embedder = load_embedder()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = VectorStoreManager(persist_dir=folder, collection_name="answers")
        chunks = split_documents(load_pdf(args.pdf))
        store.add_chunks(chunks, embedder.embed([c.page_content for c in chunks]), "doc.pdf")
        retriever = HybridRetriever(embedder, store, reranker=load_reranker())
        rows = evaluate_answers(retriever, get_llm(), questions, pause=args.pause)

    graded = [r for r in rows if r["verdict"]]
    print(f"Questions: {len(rows)}, graded: {len(graded)}")
    for key in ("correct", "faithful"):
        score = sum(r["verdict"][key] for r in graded) / len(graded) if graded else 0.0
        print(f"{key}: {score:.2f}")
    for r in graded:
        if not all(r["verdict"].values()):
            print(f"CHECK: {r['question']} -> {r['answer']} {r['verdict']}")


if __name__ == "__main__":
    main()
