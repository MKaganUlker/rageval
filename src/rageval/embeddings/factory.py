from __future__ import annotations

from rageval.core.config import EmbeddingConfig
from rageval.embeddings.base import EmbeddingModel
from rageval.embeddings.hash import HashEmbeddingModel
from rageval.embeddings.sentence_transformer import SentenceTransformerModel


def create_embedding_model(config: EmbeddingConfig) -> EmbeddingModel:
    if config.provider == "sentence-transformers":
        return SentenceTransformerModel(
            config.model,
            query_prefix=config.query_prefix,
            document_prefix=config.document_prefix,
        )
    return HashEmbeddingModel(dimensions=config.dimensions)
