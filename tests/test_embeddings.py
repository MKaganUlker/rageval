import sys

import numpy as np
import pytest

from rageval.core.config import EmbeddingConfig
from rageval.embeddings.factory import create_embedding_model
from rageval.embeddings.hash import HashEmbeddingModel
from rageval.embeddings.sentence_transformer import SentenceTransformerModel


class FakeEncoder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts, normalize_embeddings, show_progress_bar):
        assert normalize_embeddings  # the vector store compares with a plain dot product
        self.seen += texts
        return np.ones((len(texts), 3), dtype=np.float32)


def test_hash_is_the_default_and_needs_nothing_extra():
    assert isinstance(create_embedding_model(EmbeddingConfig()), HashEmbeddingModel)


def test_questions_and_documents_get_their_own_prefix():
    encoder = FakeEncoder()
    model = SentenceTransformerModel("any", "query: ", "passage: ", encoder=encoder)
    assert model.embed_texts(["a", "b"]).shape == (2, 3)
    assert model.embed_query("c").shape == (3,)
    assert encoder.seen == ["passage: a", "passage: b", "query: c"]


def test_a_missing_extra_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match=r"rageval\[local\]"):
        create_embedding_model(EmbeddingConfig(provider="sentence-transformers", model="x"))
