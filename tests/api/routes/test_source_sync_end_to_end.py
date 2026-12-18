"""End to end: ``lightrag documents sync`` replaces a changed file (RFC #5373).

The CLI's ``SourceSync`` runs against the real ``/documents/*`` route handlers
(called in process through a small adapter in place of HTTP), the real
pipeline, file-backed storages and a stub LLM that answers from markers in the
chunk text. So the source digest is recorded by the real upload, compared by
the real ``source_check``, the deletion keeps the extraction cache, and the
re-upload of the changed file sends only its edited chunk to the LLM.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from starlette.datastructures import Headers, UploadFile

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import (
    finalize_share_data,
    get_namespace_data,
    initialize_pipeline_status,
    initialize_share_data,
)
from lightrag.utils import EmbeddingFunc, Tokenizer
from lightrag_cli.sync import SourceSync, collect_local_files

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

# One paragraph per chunk, so an unchanged paragraph keeps its chunk text and
# therefore its extraction cache key.
PARAGRAPH = 64


def _paragraph(marker: str) -> str:
    return f"{marker} paragraph about {marker.lower()}.".ljust(PARAGRAPH, ".")


V1 = _paragraph("ALPHA") + _paragraph("BETA")
V2 = _paragraph("ALPHA") + _paragraph("GAMMA")
OTHER = _paragraph("DELTA")
MARKERS = ("ALPHA", "BETA", "GAMMA", "DELTA")


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


class _StubLLM:
    """Answers an extraction prompt with one entity named after its marker."""

    def __init__(self):
        self.calls: list[str] = []

    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kw):
        for marker in MARKERS:
            if f"{marker} paragraph" in prompt:
                self.calls.append(marker)
                return (
                    f"entity<|#|>{marker.title()}<|#|>concept<|#|>"
                    f"{marker.title()} is described in the {marker} paragraph.\n"
                    "<|COMPLETE|>"
                )
        raise AssertionError(f"unexpected LLM prompt: {prompt[:200]!r}")


class _InProcessClient:
    """The ``LightRAGClient`` methods ``SourceSync`` uses, on the route handlers.

    Every handler that starts background work is awaited to completion, the
    way a real server finishes it while the client polls.
    """

    def __init__(self, rag, doc_manager):
        router = _document_routes.create_document_routes(rag, doc_manager)
        self._endpoints = {r.name: r.endpoint for r in router.routes}
        self.rag = rag
        self.deletions: list[dict] = []

    async def _drain(self, tasks: set) -> None:
        while tasks:
            await asyncio.gather(*list(tasks))

    async def source_check(self, files):
        request = _document_routes.SourceCheckRequest(files=list(files))
        response = await self._endpoints["source_check"](request)
        return response.model_dump()

    async def get_pipeline_status(self):
        status = await get_namespace_data(
            "pipeline_status", workspace=self.rag.workspace
        )
        return dict(status)

    async def delete_documents(self, doc_ids, *, delete_file, delete_llm_cache):
        self.deletions.append(
            {
                "doc_ids": list(doc_ids),
                "delete_file": delete_file,
                "delete_llm_cache": delete_llm_cache,
            }
        )
        tasks: set = set()
        response = await self._endpoints["delete_document"](
            _document_routes.DeleteDocRequest(
                doc_ids=list(doc_ids),
                delete_file=delete_file,
                delete_llm_cache=delete_llm_cache,
            ),
            managed_tasks=tasks,
        )
        await self._drain(tasks)
        return response.model_dump()

    async def upload_file(self, path: Path):
        tasks: set = set()
        upload = UploadFile(
            io.BytesIO(path.read_bytes()),
            filename=path.name,
            headers=Headers({"content-type": "text/plain"}),
        )
        response = await self._endpoints["upload_to_input_dir"](
            managed_tasks=tasks, file=upload
        )
        await self._drain(tasks)
        return response.model_dump()


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data()
    yield
    finalize_share_data()


async def test_sync_replaces_only_the_changed_file_and_reuses_its_cache(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        _document_routes,
        "global_args",
        SimpleNamespace(max_upload_size=None, source_check_max_files=1000),
    )
    monkeypatch.setenv("INPUT_DIR", str(tmp_path / "inputs"))
    llm = _StubLLM()
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"sync_{uuid4().hex[:8]}",
        llm_model_func=llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        chunk_token_size=PARAGRAPH,
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=rag.workspace)
    doc_manager = _document_routes.DocumentManager(
        str(tmp_path / "inputs"), workspace=rag.workspace
    )
    client = _InProcessClient(rag, doc_manager)
    folder = tmp_path / "kb"
    folder.mkdir()
    notes = folder / "notes.txt"
    notes.write_text(V1)
    (folder / "other.txt").write_text(OTHER)

    def runner():
        return SourceSync(client, interval_seconds=0.01, timeout_seconds=30)

    async def sync():
        files, _ = collect_local_files([folder], None)
        return await runner().run(files)

    try:
        first = await sync()
        assert first.summary() == {"uploaded": 2}
        assert sorted(llm.calls) == ["ALPHA", "BETA", "DELTA"]
        # The upload recorded the digest of the bytes it streamed.
        docs = await rag.doc_status.get_docs_by_statuses([DocStatus.PROCESSED])
        by_path = {status.file_path: status for status in docs.values()}
        assert by_path["notes.txt"].metadata["source_sha256"] == (
            hashlib.sha256(V1.encode()).hexdigest()
        )

        # Nothing changed: no deletion, no upload, no LLM call.
        llm.calls.clear()
        unchanged = await sync()
        assert unchanged.summary() == {"unchanged": 2}
        assert client.deletions == []
        assert llm.calls == []

        notes.write_text(V2)
        replaced = await sync()

        assert replaced.in_step
        outcome = {f.name: f for f in replaced.files}
        assert outcome["notes.txt"].result == "uploaded"
        assert outcome["notes.txt"].action == "replace"
        assert outcome["other.txt"].result == "unchanged"
        assert outcome["notes.txt"].doc_id is not None
        assert client.deletions == [
            {
                "doc_ids": [outcome["notes.txt"].doc_id],
                "delete_file": True,
                "delete_llm_cache": False,
            }
        ]
        # ALPHA's chunk did not change: its extraction came from the cache the
        # deletion kept, so only the edited paragraph reached the LLM.
        assert llm.calls == ["GAMMA"]
        labels = set(await rag.chunk_entity_relation_graph.get_all_labels())
        assert labels == {"Alpha", "Gamma", "Delta"}
        docs = await rag.doc_status.get_docs_by_statuses([DocStatus.PROCESSED])
        by_path = {status.file_path: status for status in docs.values()}
        assert by_path["notes.txt"].metadata["source_sha256"] == (
            hashlib.sha256(V2.encode()).hexdigest()
        )
    finally:
        await rag.finalize_storages()
