from __future__ import annotations

from typing import Any, cast

import numpy as np

from rageval.embeddings.base import EmbeddingModel, FloatArray


class SentenceTransformerModel(EmbeddingModel):
    """A trained embedding model that runs locally. Needs the optional extra `local`."""

    def __init__(
        self,
        model: str,
        query_prefix: str = "",
        document_prefix: str = "",
        encoder: Any | None = None,
    ) -> None:
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.encoder = encoder if encoder is not None else _load(model)

    def _encode(self, texts: list[str]) -> FloatArray:
        # Unit vectors, so that the vector store's dot product is the cosine similarity.
        vectors = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return cast(FloatArray, np.asarray(vectors, dtype=np.float64))

    def embed_texts(self, texts: list[str]) -> FloatArray:
        return self._encode([self.document_prefix + text for text in texts])

    def embed_query(self, query: str) -> FloatArray:
        return cast(FloatArray, self._encode([self.query_prefix + query])[0])


def _load(model: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        message = 'This provider needs an extra package: pip install "rageval[local]"'
        raise RuntimeError(message) from error
    return SentenceTransformer(model)
