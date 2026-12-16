"""Opt-in Qdrant quantization, on-disk vectors and search params (``QDRANT_*``).

Three things are pinned, against a mocked client:

* ``QdrantTuning.from_env``: unset means "leave it to the server / the
  collection", and a bad value fails at construction naming the variable;
* a NEW collection is created with the configured quantization and on-disk
  setting;
* an EXISTING collection is updated in place only where a variable is set and
  differs, so a server started without the variable never undoes a setting.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip(
    "qdrant_client", reason="qdrant-client is required for Qdrant storage tests"
)

from qdrant_client import models  # noqa: E402

from lightrag.kg.qdrant_impl import (  # noqa: E402
    QdrantTuning,
    QdrantVectorDBStorage,
)
from lightrag.kg.shared_storage import initialize_share_data  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402

pytestmark = pytest.mark.offline

_TUNING_VARS = (
    "QDRANT_QUANTIZATION",
    "QDRANT_QUANTIZATION_ALWAYS_RAM",
    "QDRANT_VECTORS_ON_DISK",
    "QDRANT_SEARCH_HNSW_EF",
    "QDRANT_SEARCH_RESCORE",
    "QDRANT_SEARCH_OVERSAMPLING",
)

_SCALAR_IN_RAM = models.ScalarQuantization(
    scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
)
_BINARY_IN_RAM = models.BinaryQuantization(
    binary=models.BinaryQuantizationConfig(always_ram=True)
)
_BINARY_NOT_IN_RAM = models.BinaryQuantization(
    binary=models.BinaryQuantizationConfig(always_ram=False)
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _TUNING_VARS:
        monkeypatch.delenv(name, raising=False)


def _set_env(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)


# ---------------------------------------------------------------------------
# from_env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env, expected, search_params",
    [
        pytest.param({}, QdrantTuning(), None, id="unset"),
        # Blank (``KEY=`` in .env / Compose) is unset too, not "false".
        pytest.param(
            {"QDRANT_QUANTIZATION": " ", "QDRANT_VECTORS_ON_DISK": ""},
            QdrantTuning(),
            None,
            id="blank",
        ),
        pytest.param(
            {
                "QDRANT_QUANTIZATION": "Binary",
                "QDRANT_QUANTIZATION_ALWAYS_RAM": "false",
                "QDRANT_VECTORS_ON_DISK": "true",
                "QDRANT_SEARCH_HNSW_EF": "96",
                "QDRANT_SEARCH_RESCORE": "true",
                "QDRANT_SEARCH_OVERSAMPLING": "2.5",
            },
            QdrantTuning(
                quantization="binary",
                quantization_always_ram=False,
                vectors_on_disk=True,
                search_hnsw_ef=96,
                search_rescore=True,
                search_oversampling=2.5,
            ),
            models.SearchParams(
                hnsw_ef=96,
                quantization=models.QuantizationSearchParams(
                    rescore=True, oversampling=2.5
                ),
            ),
            id="all-set",
        ),
        # hnsw_ef alone sends no quantization block, so the server keeps its
        # own rescore / oversampling defaults.
        pytest.param(
            {"QDRANT_SEARCH_HNSW_EF": "128"},
            QdrantTuning(search_hnsw_ef=128),
            models.SearchParams(hnsw_ef=128),
            id="hnsw-ef-only",
        ),
    ],
)
def test_from_env_reads_only_what_is_set(monkeypatch, env, expected, search_params):
    _set_env(monkeypatch, env)

    tuning = QdrantTuning.from_env()

    assert tuning == expected
    assert tuning.search_params() == search_params


@pytest.mark.parametrize(
    "name, value",
    [
        ("QDRANT_QUANTIZATION", "product"),
        ("QDRANT_QUANTIZATION_ALWAYS_RAM", "ture"),
        ("QDRANT_VECTORS_ON_DISK", "maybe"),
        ("QDRANT_SEARCH_HNSW_EF", "0"),
        ("QDRANT_SEARCH_HNSW_EF", "fast"),
        ("QDRANT_SEARCH_RESCORE", "2"),
        ("QDRANT_SEARCH_OVERSAMPLING", "0.5"),
        ("QDRANT_SEARCH_OVERSAMPLING", "nan"),
    ],
)
def test_a_bad_value_fails_storage_construction_naming_the_variable(
    monkeypatch, name, value
):
    """Construction, not the first query: ``__post_init__`` reads the env."""
    initialize_share_data(workers=1)
    monkeypatch.setenv(name, value)

    async def embed(texts, **kwargs):
        return np.zeros((len(texts), 8))

    with pytest.raises(ValueError, match=name):
        QdrantVectorDBStorage(
            namespace="chunks",
            workspace="ws",
            global_config={
                "embedding_batch_num": 10,
                "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
            },
            embedding_func=EmbeddingFunc(embedding_dim=8, func=embed, model_name="m"),
        )


# ---------------------------------------------------------------------------
# setup_collection
# ---------------------------------------------------------------------------


def _client(*, exists, quantization=None, on_disk=None):
    """A client holding no legacy collection and, when ``exists``, the target
    collection with the given stored settings."""
    client = MagicMock()
    client.collection_exists.side_effect = lambda name: exists and name == "coll"
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            quantization_config=quantization,
            params=SimpleNamespace(
                vectors=models.VectorParams(
                    size=8, distance=models.Distance.COSINE, on_disk=on_disk
                )
            ),
        )
    )
    client.count.return_value.count = 1
    return client


def _setup(client, tuning):
    QdrantVectorDBStorage.setup_collection(
        client,
        "coll",
        namespace="entities",
        workspace="ws",
        vectors_config=models.VectorParams(
            size=8,
            distance=models.Distance.COSINE,
            on_disk=tuning.vectors_on_disk,
        ),
        hnsw_config=models.HnswConfigDiff(payload_m=16, m=0),
        model_suffix="m_8d",
        tuning=tuning,
    )


@pytest.mark.parametrize(
    "tuning, quantization_kwargs",
    [
        pytest.param(QdrantTuning(), {}, id="unset"),
        pytest.param(QdrantTuning(quantization="none"), {}, id="none"),
        pytest.param(
            QdrantTuning(quantization="scalar", vectors_on_disk=True),
            {"quantization_config": _SCALAR_IN_RAM},
            id="scalar-on-disk",
        ),
        pytest.param(
            QdrantTuning(quantization="binary", quantization_always_ram=False),
            {"quantization_config": _BINARY_NOT_IN_RAM},
            id="binary",
        ),
    ],
)
def test_a_new_collection_is_created_with_the_tuning(tuning, quantization_kwargs):
    client = _client(exists=False)

    _setup(client, tuning)

    client.create_collection.assert_called_once_with(
        "coll",
        vectors_config=models.VectorParams(
            size=8, distance=models.Distance.COSINE, on_disk=tuning.vectors_on_disk
        ),
        hnsw_config=models.HnswConfigDiff(payload_m=16, m=0),
        **quantization_kwargs,
    )
    client.update_collection.assert_not_called()


@pytest.mark.parametrize(
    "stored, tuning, update",
    [
        # Unset leaves whatever another server applied.
        pytest.param(
            {"quantization": _BINARY_IN_RAM, "on_disk": True},
            QdrantTuning(),
            None,
            id="unset-keeps-stored",
        ),
        pytest.param(
            {"quantization": _BINARY_IN_RAM},
            QdrantTuning(quantization="binary"),
            None,
            id="already-matches",
        ),
        pytest.param(
            {},
            QdrantTuning(quantization="scalar"),
            {"quantization_config": _SCALAR_IN_RAM},
            id="enable",
        ),
        pytest.param(
            {"quantization": _BINARY_IN_RAM},
            QdrantTuning(quantization="binary", quantization_always_ram=False),
            {"quantization_config": _BINARY_NOT_IN_RAM},
            id="always-ram-changed",
        ),
        pytest.param(
            {"quantization": _SCALAR_IN_RAM},
            QdrantTuning(quantization="none"),
            {"quantization_config": models.Disabled.DISABLED},
            id="disable",
        ),
        pytest.param(
            {},
            QdrantTuning(quantization="none"),
            None,
            id="none-on-unquantized",
        ),
        pytest.param(
            {"on_disk": None},
            QdrantTuning(vectors_on_disk=True),
            {"vectors_config": {"": models.VectorParamsDiff(on_disk=True)}},
            id="move-to-disk",
        ),
        pytest.param(
            {"on_disk": None},
            QdrantTuning(vectors_on_disk=False),
            None,
            id="default-is-in-ram",
        ),
    ],
)
def test_an_existing_collection_is_updated_only_where_set_and_different(
    stored, tuning, update
):
    client = _client(exists=True, **stored)

    _setup(client, tuning)

    client.create_collection.assert_not_called()
    if update is None:
        client.update_collection.assert_not_called()
    else:
        client.update_collection.assert_called_once_with(
            collection_name="coll", **update
        )
