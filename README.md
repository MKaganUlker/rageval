# RAGEval

[![CI](https://github.com/MKaganUlker/rageval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MKaganUlker/rageval/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python framework that measures the retrieval half of a RAG system. When an answer is wrong, it tells you
whether the right document was found at all, before you blame the model.

It runs from a YAML file, offline and without API keys, and gives the same result every time.

[![RAGEval dashboard showing a run on 100 SQuAD questions](docs/dashboard.png)](https://mkaganulker.github.io/rageval-dashboard/)

*A real run in the companion [dashboard](https://github.com/MKaganUlker/rageval-dashboard)
([live demo](https://mkaganulker.github.io/rageval-dashboard/)): on 100 SQuAD questions, the word-hashing baseline finds the
right paragraph in its top 5 for 39. The other 61 are listed worst first.*

## Quick start

```bash
git clone https://github.com/MKaganUlker/rageval.git && cd rageval
pip install .

rageval init-dataset --output data/demo
rageval init-config --output demo.yaml --dataset-dir data/demo
rageval validate --config demo.yaml
rageval run --config demo.yaml          # writes a JSON and a Markdown report to outputs/
```

Your own data is two JSONL files, documents and questions: see [docs/usage.md](docs/usage.md).

## Metrics

| Metric | Question it answers |
|---|---|
| Hit Rate@K | Was at least one right document in the top K? |
| Recall@K | How many of the right documents were found? |
| Precision@K | How much of what was returned is right? |
| MRR | How high up is the first right document? |

## How it works

```mermaid
flowchart LR
    A[JSONL Documents] --> B[Dataset Loader]
    C[JSONL Questions] --> B
    B --> D[Chunker]
    D --> E[Embedding Model]
    E --> F[Vector Store]
    F --> G[Retriever]
    G --> H[Retrieval Evaluator]
    H --> I[Metrics]
    I --> J[JSON Report]
    I --> K[Markdown Report]
```

- **Typed end to end:** Pydantic schemas for datasets, configs and results, strict mypy.
- **Replaceable parts:** embeddings, vector store and retriever sit behind small interfaces.
- **Checked before it runs:** a config or dataset mistake, such as a question that points to a missing document, is
  reported before the evaluation starts.
- **Tested as users get it:** CI builds the wheel, installs it and runs the quick start, next to the unit tests on
  Python 3.10 to 3.12.

## Limits

- The built-in embedding only hashes words, so it has no idea of meaning. It is a baseline to compare against.
- Vectors are kept in memory and compared one by one, which is fine for thousands of chunks, not millions.
- Only retrieval is measured, not the generated answer. For evaluating a whole agent, see
  [support-agent-evals](https://github.com/MKaganUlker/support-agent-evals).

Next: SentenceTransformers embeddings, a BM25 retriever and comparing two runs.

## Development

```bash
pip install -e ".[dev]"
ruff check . && mypy src && pytest
```

[Architecture](docs/architecture.md) | [Changelog](CHANGELOG.md) | [Contributing](CONTRIBUTING.md) | MIT License
