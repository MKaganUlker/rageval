# Changelog

All notable changes to this project will be documented in this file.

This project follows a simple versioned changelog format.

## [Unreleased]

## [0.3.0] - 2026-12-29

### Added

- `sentence-transformers` embeddings with separate query and document prefixes (optional extra `local`).
- A SQuAD benchmark that compares embeddings on a GitHub runner.

### Removed

- `faiss-cpu` from the `local` extra; nothing used it.

## [0.2.1] - 2026-12-29

### Changed

- Shorter README; dataset and config formats moved to `docs/usage.md`.

### Fixed

- A normal `pip install` left out `rageval.reports`, so the `rageval` command failed to start.
- The package version was 0.1.0 while the program reported 0.2.0. Both now come from one place.

## [0.2.0] - 2026-07-08

### Added

- Dataset validation command.
- Configuration validation checks.
- Starter dataset generator.
- Starter config generator.
- CLI integration tests.
- Changelog.
- Contribution guide.
- Release checklist.
- Updated README with the current v0.2 workflow.

### Changed

- Improved CLI validation flow with clearer error messages.
- Updated roadmap to reflect the current project direction.

## [0.1.0] - Initial Retrieval Evaluation Baseline

### Added

- Installable Python package.
- Typer-based CLI.
- Config-driven evaluation runner.
- JSONL document loader.
- JSONL evaluation example loader.
- Fixed-size chunking.
- Deterministic offline hash embeddings.
- In-memory dense vector search.
- Retrieval metrics:
  - Hit Rate@K
  - Recall@K
  - Precision@K
  - MRR
- JSON report output.
- Markdown report output.
- Ruff, mypy, pytest, and GitHub Actions CI.