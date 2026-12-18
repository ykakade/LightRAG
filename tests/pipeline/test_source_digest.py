"""Source-file digest in doc_status metadata (RFC #5373, HKUDS/LightRAG#5373).

``apipeline_enqueue_documents(..., source_digests=...)`` writes
``metadata.source_sha256`` / ``source_size`` into the initial doc_status row.
The carry-over across transitions and the FAILED -> PENDING reset are pinned
in ``test_pipeline_release_closure.py`` and ``test_doc_status_reset_metadata``;
a duplicate-attempt row's digest in ``test_duplicate_track_id_retrieval.py``.
This file pins the validation (a malformed digest must never be stored, since
``/documents/source_check`` would then misreport the file forever) and the
file-hashing helper the routes use.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id
from lightrag.utils_pipeline import (
    hash_source_file,
    normalize_source_digest,
    read_source_digest,
)

pytestmark = pytest.mark.offline

_HEX = "0123456789abcdef" * 4


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _dummy_embedding(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


async def _dummy_llm(*args, **kwargs) -> str:
    return "ok"


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data()
    yield
    finalize_share_data()


async def _build_rag(tmp_path) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"digest-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    return rag


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"sha256": _HEX[:-1], "size": 1}, id="short-hash"),
        pytest.param({"sha256": "g" * 64, "size": 1}, id="non-hex"),
        pytest.param({"sha256": _HEX, "size": -1}, id="negative-size"),
        pytest.param({"sha256": _HEX, "size": True}, id="bool-size"),
        pytest.param({"sha256": _HEX, "size": "10"}, id="string-size"),
        pytest.param({"sha256": _HEX}, id="missing-size"),
        pytest.param("0" * 64, id="not-a-mapping"),
    ],
)
def test_malformed_digest_is_refused(value):
    with pytest.raises(ValueError):
        normalize_source_digest(value)


def test_digest_is_stored_lowercase_and_read_back():
    stored = normalize_source_digest({"sha256": _HEX.upper(), "size": 7})
    assert stored == {"source_sha256": _HEX, "source_size": 7}
    assert read_source_digest(stored) == (_HEX, 7)
    # A record without a usable hash reads as "no digest", whatever else it has.
    assert read_source_digest({"source_size": 7}) is None
    assert read_source_digest({"source_sha256": "zz", "source_size": 7}) is None
    # A malformed size does not throw the hash away.
    assert read_source_digest({"source_sha256": _HEX, "source_size": "7"}) == (
        _HEX,
        None,
    )


def test_enqueue_refuses_a_malformed_digest_before_writing(tmp_path):
    async def _run():
        rag = await _build_rag(tmp_path)
        try:
            with pytest.raises(ValueError, match="sha256"):
                await rag.apipeline_enqueue_documents(
                    ["first body", "second body"],
                    file_paths=["a.txt", "b.txt"],
                    source_digests=[
                        {"sha256": _HEX, "size": 10},
                        {"sha256": "nothex", "size": 11},
                    ],
                )
            # Neither row was written: the valid first digest did not slip in.
            for name in ("a.txt", "b.txt"):
                doc_id = compute_mdhash_id(name, prefix="doc-")
                assert await rag.doc_status.get_by_id(doc_id) is None

            with pytest.raises(ValueError, match="Number of source digests"):
                await rag.apipeline_enqueue_documents(
                    ["only body"],
                    file_paths=["c.txt"],
                    source_digests=[None, {"sha256": _HEX, "size": 1}],
                )
        finally:
            await rag.finalize_storages()

    asyncio.run(_run())


def test_enqueue_writes_digest_per_document(tmp_path):
    """Aligned list: each row gets its own digest, a ``None`` entry none."""

    async def _run():
        rag = await _build_rag(tmp_path)
        try:
            await rag.apipeline_enqueue_documents(
                ["first body", "second body"],
                file_paths=["a.txt", "b.txt"],
                source_digests=[{"sha256": _HEX, "size": 10}, None],
            )
            first = await rag.doc_status.get_by_id(
                compute_mdhash_id("a.txt", prefix="doc-")
            )
            second = await rag.doc_status.get_by_id(
                compute_mdhash_id("b.txt", prefix="doc-")
            )
            assert first["metadata"]["source_sha256"] == _HEX
            assert first["metadata"]["source_size"] == 10
            assert "source_sha256" not in second["metadata"]
            assert "source_size" not in second["metadata"]
        finally:
            await rag.finalize_storages()

    asyncio.run(_run())


def test_hash_source_file_streams_bytes_and_refuses_symlinks(tmp_path):
    payload = os.urandom(3 * 1024 * 1024 + 17)  # spans several read blocks
    target = tmp_path / "source.bin"
    target.write_bytes(payload)
    assert hash_source_file(target) == (
        hashlib.sha256(payload).hexdigest(),
        len(payload),
    )

    link = tmp_path / "link.bin"
    link.symlink_to(target)
    with pytest.raises(OSError):
        hash_source_file(link)
    with pytest.raises(OSError):
        hash_source_file(tmp_path)
