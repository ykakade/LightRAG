"""``POST /documents/source_check`` (RFC #5373, HKUDS/LightRAG#5373).

The client sends basenames with the SHA-256 of their bytes; the server answers
``new`` / ``unchanged`` / ``changed`` / ``failed`` / ``in_progress`` /
``pending_file`` per file, read-only, in every pipeline state. The stored hash
is ``metadata.source_sha256`` (basis ``recorded``); a record written before
that existed is compared by hashing its stored source file on demand (basis
``stored_file``), and one with neither reads ``changed`` (basis ``none``), the
safe direction. The rows here live in a real JSON doc_status store, so the
name lookup is the same canonical-basename / Unicode-spelling resolution the
upload pre-check uses.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
import unicodedata
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from pydantic import ValidationError

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

from lightrag import LightRAG  # noqa: E402
from lightrag.base import DocStatus  # noqa: E402
from lightrag.constants import PARSED_DIR_NAME  # noqa: E402
from lightrag.kg.shared_storage import (  # noqa: E402
    finalize_share_data,
    get_namespace_data,
    initialize_pipeline_status,
    initialize_share_data,
)
from lightrag.utils import EmbeddingFunc, Tokenizer  # noqa: E402

DocumentManager = _document_routes.DocumentManager
SourceCheckRequest = _document_routes.SourceCheckRequest
HTTPException = _document_routes.HTTPException

pytestmark = pytest.mark.offline


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


@pytest.fixture
async def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _document_routes,
        "global_args",
        SimpleNamespace(max_upload_size=None, source_check_max_files=1000),
    )
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"srccheck-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=rag.workspace)
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    doc_manager = DocumentManager(str(input_dir))
    router = _document_routes.create_document_routes(rag, doc_manager)
    endpoint = next(r.endpoint for r in router.routes if r.name == "source_check")
    try:
        yield SimpleNamespace(rag=rag, input_dir=doc_manager.input_dir, check=endpoint)
    finally:
        await rag.finalize_storages()


async def _row(rag, doc_id, name, status, metadata=None):
    await rag.doc_status.upsert(
        {
            doc_id: {
                "status": status,
                "content_summary": "",
                "content_length": 0,
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "file_path": name,
                "track_id": f"track-{doc_id}",
                "metadata": metadata or {},
            }
        }
    )


def _recorded(data: bytes) -> dict:
    return {"source_sha256": _sha(data), "source_size": len(data)}


async def _check(rig, files):
    response = await rig.check(SourceCheckRequest(files=files))
    return [entry.model_dump() for entry in response.files]


async def test_every_state_in_request_order_while_the_pipeline_is_busy(rig):
    rag, inputs = rig.rag, rig.input_dir
    parsed = inputs / PARSED_DIR_NAME
    parsed.mkdir()

    await _row(rag, "doc-same", "same.txt", DocStatus.PROCESSED, _recorded(b"AAAAA"))
    await _row(rag, "doc-edit", "edit.txt", DocStatus.PROCESSED, _recorded(b"AAAAA"))
    # Records written before source digests existed: their stored source is
    # hashed on demand. The archived copy carries the hint-bearing physical
    # name recorded in ``source_file``.
    await _row(
        rag,
        "doc-legacy",
        "legacy.txt",
        DocStatus.PROCESSED,
        {"source_file": "legacy.[native].txt"},
    )
    (parsed / "legacy.[native].txt").write_bytes(b"legacy bytes")
    await _row(rag, "doc-legedit", "legedit.txt", DocStatus.PROCESSED)
    (parsed / "legedit.txt").write_bytes(b"legacy bytes")
    await _row(rag, "doc-lost", "lost.txt", DocStatus.PROCESSED)
    await _row(rag, "doc-fail", "broken.txt", DocStatus.FAILED, _recorded(b"x"))
    await _row(rag, "doc-queued", "queued.txt", DocStatus.PENDING)
    await _row(rag, "doc-going", "going.txt", DocStatus.DELETING)
    (inputs / "waiting.[native].txt").write_bytes(b"waits for a scan")

    # Read-only and allowed in every pipeline state (RFC #5373).
    status = await get_namespace_data("pipeline_status", workspace=rag.workspace)
    status.update({"busy": True, "destructive_busy": True})

    results = await _check(
        rig,
        [
            {"name": "same.txt", "sha256": _sha(b"AAAAA").upper(), "size": 5},
            # Same size, different bytes: only the hash can tell.
            {"name": "edit.txt", "sha256": _sha(b"BBBBB"), "size": 5},
            {"name": "legacy.txt", "sha256": _sha(b"legacy bytes")},
            {"name": "legedit.txt", "sha256": _sha(b"edited legacy")},
            {"name": "lost.txt", "sha256": _sha(b"anything")},
            {"name": "broken.txt", "sha256": _sha(b"x")},
            {"name": "queued.txt", "sha256": _sha(b"q")},
            {"name": "going.txt", "sha256": _sha(b"g")},
            {"name": "waiting.txt", "sha256": _sha(b"waits for a scan")},
            {"name": "fresh.txt", "sha256": _sha(b"fresh")},
        ],
    )

    assert [(r["name"], r["state"], r["basis"]) for r in results] == [
        ("same.txt", "unchanged", "recorded"),
        ("edit.txt", "changed", "recorded"),
        ("legacy.txt", "unchanged", "stored_file"),
        ("legedit.txt", "changed", "stored_file"),
        ("lost.txt", "changed", "none"),
        ("broken.txt", "failed", None),
        ("queued.txt", "in_progress", None),
        ("going.txt", "in_progress", None),
        ("waiting.txt", "pending_file", None),
        ("fresh.txt", "new", None),
    ]
    by_name = {r["name"]: r for r in results}
    assert by_name["edit.txt"]["doc_id"] == "doc-edit"
    assert by_name["edit.txt"]["doc_status"] == "processed"
    assert by_name["edit.txt"]["track_id"] == "track-doc-edit"
    assert by_name["queued.txt"]["doc_status"] == "pending"
    assert by_name["fresh.txt"]["doc_id"] is None

    # Not back-filled: hashing a legacy record's stored file writes nothing.
    legacy = await rag.doc_status.get_by_id("doc-legacy")
    assert "source_sha256" not in (legacy.get("metadata") or {})


async def test_unicode_spelling_and_parser_hint_resolve_to_the_record(rig):
    nfc = unicodedata.normalize("NFC", "café.txt")
    await _row(rig.rag, "doc-cafe", nfc, DocStatus.PROCESSED, _recorded(b"menu"))

    results = await _check(
        rig,
        [
            {
                "name": unicodedata.normalize("NFD", "café.[native].txt"),
                "sha256": _sha(b"menu"),
            }
        ],
    )

    assert results[0]["state"] == "unchanged"
    assert results[0]["doc_id"] == "doc-cafe"


async def test_size_mismatch_answers_without_reading_the_stored_file(rig, monkeypatch):
    await _row(rig.rag, "doc-big", "big.bin", DocStatus.PROCESSED)
    (rig.input_dir / PARSED_DIR_NAME).mkdir()
    (rig.input_dir / PARSED_DIR_NAME / "big.bin").write_bytes(b"0123456789")
    hashed = []
    real_hash = _document_routes.hash_source_file

    def spy(path):
        hashed.append(path)
        return real_hash(path)

    monkeypatch.setattr(_document_routes, "hash_source_file", spy)

    results = await _check(
        rig, [{"name": "big.bin", "sha256": _sha(b"0123456789"), "size": 11}]
    )

    assert (results[0]["state"], results[0]["basis"]) == ("changed", "stored_file")
    assert hashed == []


async def test_a_symlinked_stored_source_is_never_followed(rig, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"same bytes")
    await _row(rig.rag, "doc-link", "link.txt", DocStatus.PROCESSED)
    (rig.input_dir / PARSED_DIR_NAME).mkdir()
    (rig.input_dir / PARSED_DIR_NAME / "link.txt").symlink_to(outside)

    results = await _check(rig, [{"name": "link.txt", "sha256": _sha(b"same bytes")}])

    assert (results[0]["state"], results[0]["basis"]) == ("changed", "none")


@pytest.mark.parametrize(
    "names",
    [
        pytest.param(["a.txt", "a.[native].txt"], id="parser-hint"),
        pytest.param(
            [
                unicodedata.normalize("NFC", "é.txt"),
                unicodedata.normalize("NFD", "é.txt"),
            ],
            id="unicode-spelling",
        ),
    ],
)
async def test_two_entries_for_one_canonical_file_are_a_422(rig, names):
    with pytest.raises(HTTPException) as excinfo:
        await _check(rig, [{"name": n, "sha256": _sha(b"x")} for n in names])

    assert excinfo.value.status_code == 422
    assert "same canonical file" in excinfo.value.detail


async def test_more_files_than_the_limit_is_a_422(rig, monkeypatch):
    monkeypatch.setattr(
        _document_routes, "global_args", SimpleNamespace(source_check_max_files=2)
    )
    files = [{"name": f"f{i}.txt", "sha256": _sha(b"x")} for i in range(3)]

    with pytest.raises(HTTPException) as excinfo:
        await _check(rig, files)

    assert excinfo.value.status_code == 422
    assert "at most 2" in excinfo.value.detail
    # At the limit it answers.
    assert len(await _check(rig, files[:2])) == 2


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({"name": "dir/a.txt", "sha256": "0" * 64}, id="path"),
        pytest.param({"name": "..", "sha256": "0" * 64}, id="dot-dot"),
        pytest.param({"name": "a\x00.txt", "sha256": "0" * 64}, id="control-char"),
        pytest.param({"name": "a.txt", "sha256": "0" * 63}, id="short-hash"),
        pytest.param({"name": "a.txt", "sha256": "0" * 64, "size": -1}, id="neg-size"),
        pytest.param({"name": "a.txt", "sha256": "0" * 64, "x": 1}, id="extra-field"),
    ],
)
def test_malformed_entries_are_validation_errors(entry):
    with pytest.raises(ValidationError):
        SourceCheckRequest(files=[entry])


def test_an_empty_request_is_a_validation_error():
    with pytest.raises(ValidationError):
        SourceCheckRequest(files=[])
