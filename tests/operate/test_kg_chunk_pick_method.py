"""``kg_chunk_pick_method`` and ``kg_relation_order`` are validated and
canonicalized once, at construction.

An unknown spelling used to be accepted and then matched neither ``VECTOR``
nor ``WEIGHT`` on every KG query, so all entity and relation chunks were
silently dropped.
"""

from __future__ import annotations

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.operate import (
    normalize_kg_chunk_pick_method,
    normalize_kg_relation_order,
)
from lightrag.utils import EmbeddingFunc, Tokenizer

pytestmark = pytest.mark.offline


class _FakeTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


async def _unused_llm(*_args, **_kwargs) -> str:
    return ""


async def _unused_embedding(texts: list[str]) -> np.ndarray:
    return np.zeros((len(texts), 8), dtype=np.float32)


@pytest.mark.parametrize(
    ("normalize", "given", "expected"),
    [
        (normalize_kg_chunk_pick_method, "vector", "VECTOR"),
        (normalize_kg_chunk_pick_method, " Weight ", "WEIGHT"),
        (normalize_kg_relation_order, "degree", "DEGREE"),
        (normalize_kg_relation_order, " Seed ", "SEED"),
    ],
)
def test_normalize_accepts_any_case_and_padding(normalize, given, expected):
    assert normalize(given) == expected


@pytest.mark.parametrize(
    ("normalize", "env_name", "invalid"),
    [
        (normalize_kg_chunk_pick_method, "KG_CHUNK_PICK_METHOD", "WEIGTH"),
        (normalize_kg_chunk_pick_method, "KG_CHUNK_PICK_METHOD", None),
        (normalize_kg_relation_order, "KG_RELATION_ORDER", "SEEDS"),
        (normalize_kg_relation_order, "KG_RELATION_ORDER", None),
    ],
    ids=["typo", "not_a_string", "relation_order_typo", "relation_order_not_a_string"],
)
def test_normalize_rejects_unknown_values(normalize, env_name, invalid):
    with pytest.raises(ValueError, match=env_name):
        normalize(invalid)


@pytest.mark.parametrize(
    ("field_name", "env_name", "env_value", "expected"),
    [
        ("kg_chunk_pick_method", "KG_CHUNK_PICK_METHOD", "   ", "VECTOR"),
        ("kg_chunk_pick_method", "KG_CHUNK_PICK_METHOD", "weight", "weight"),
        ("kg_relation_order", "KG_RELATION_ORDER", "   ", "DEGREE"),
        ("kg_relation_order", "KG_RELATION_ORDER", "seed", "seed"),
    ],
    ids=[
        "blank_env_uses_default",
        "env_read_at_construction",
        "relation_order_blank_env_uses_default",
        "relation_order_env_read_at_construction",
    ],
)
def test_field_default_reads_env_and_treats_blank_as_unset(
    monkeypatch, field_name, env_name, env_value, expected
):
    """A blank ``KG_CHUNK_PICK_METHOD=`` in .env must not fail the startup check."""
    monkeypatch.setenv(env_name, env_value)
    field = LightRAG.__dataclass_fields__[field_name]

    assert field.default_factory() == expected


def test_storage_snapshot_holds_the_canonical_value(tmp_path):
    """The query path reads the storages' config snapshot, never normalizing again."""
    rag = LightRAG(
        working_dir=str(tmp_path),
        llm_model_func=_unused_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_unused_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _FakeTokenizer()),
        kg_chunk_pick_method="weight",
        kg_relation_order="seed",
    )

    assert rag.kg_chunk_pick_method == "WEIGHT"
    assert rag.text_chunks.global_config["kg_chunk_pick_method"] == "WEIGHT"
    # Local retrieval orders relations by the graph storage's snapshot.
    assert rag.kg_relation_order == "SEED"
    assert rag.chunk_entity_relation_graph.global_config["kg_relation_order"] == "SEED"
