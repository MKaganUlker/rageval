"""Turns the SQuAD 1.1 dev set into a RAGEval dataset: paragraphs become documents, and the
paragraph a question was written for is the one the retriever should find.

Usage: python benchmarks/squad.py dev-v1.1.json out_dir
"""

import json
import random
import sys
from pathlib import Path

PARAGRAPHS, QUESTIONS = 500, 100


def main(source: str, out_dir: str) -> None:
    rng = random.Random(7)
    paragraphs = [
        (f"{article['title']}-{i}", article["title"], p)
        for article in json.loads(Path(source).read_text(encoding="utf-8"))["data"]
        for i, p in enumerate(article["paragraphs"])
    ]
    sample = rng.sample(paragraphs, PARAGRAPHS)
    documents = [{"id": d, "text": p["context"], "metadata": {"title": t}} for d, t, p in sample]
    questions = [
        {
            "id": f"q{n}",
            "question": (qa := rng.choice(p["qas"]))["question"].strip(),
            "expected_answer": qa["answers"][0]["text"],
            "expected_document_ids": [d],
        }
        for n, (d, _, p) in enumerate(rng.sample(sample, QUESTIONS), 1)
    ]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("documents", documents), ("questions", questions)):
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        (out / f"{name}.jsonl").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
