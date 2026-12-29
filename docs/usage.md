# Usage

## Dataset format

RAGEval currently uses JSONL files for documents and evaluation questions.

### Documents

Each line in `documents.jsonl` represents one source document.

```json
{"id":"doc-1","text":"Document text...","metadata":{"source":"sample"}}
```

Required fields:

* `id`: unique document identifier
* `text`: document content

Optional fields:

* `metadata`: extra information such as source, category, author, page, or URL

### Evaluation questions

Each line in `questions.jsonl` represents one evaluation example.

```json
{"id":"q-1","question":"What is RAG?","expected_answer":"RAG combines retrieval with generation.","expected_document_ids":["doc-1"],"metadata":{"difficulty":"easy"}}
```

Required fields:

* `id`: unique question identifier
* `question`: user question
* `expected_answer`: reference answer
* `expected_document_ids`: list of documents expected to be retrieved

Optional fields:

* `metadata`: extra information such as difficulty, topic, category, or source

## Configuration format

`configs/baseline.yaml`:

```yaml
run_name: baseline

dataset:
  documents_path: examples/sample_documents.jsonl
  questions_path: examples/sample_questions.jsonl

chunking:
  strategy: fixed
  chunk_size: 500
  chunk_overlap: 80

embedding:
  provider: hash
  model: hash-embedding-v1
  dimensions: 384

retriever:
  top_k: 3

report:
  output_dir: outputs
```

## Validation

RAGEval validates both the configuration and the dataset before running an evaluation.

It checks for issues such as:

* missing config files
* missing document files
* missing question files
* invalid `chunk_size`
* invalid `chunk_overlap`
* invalid `top_k`
* invalid embedding dimensions
* evaluation questions referencing missing document IDs
* empty document datasets
* empty evaluation datasets

Run validation with:

```bash
rageval validate --config configs/my_config.yaml
```

A valid setup should report that the config and dataset are valid.
