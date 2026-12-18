"""``lightrag documents sync`` against a mocked server (RFC #5373).

The fake server below speaks the real HTTP routes the sync uses
(``/documents/source_check``, ``/documents/pipeline_status``,
``/documents/delete_document``, ``/documents/upload``,
``/documents/supported_file_types``) over aiohttp, so the client's request
bodies are what is asserted. It keeps a tiny workspace: one record per name
with a status and the SHA-256 of its source, plus the names waiting in its
input directory.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from lightrag_cli.cli import build_parser, dispatch_command
from lightrag_cli.client import (
    LightRAGClient,
    LightRAGClientConfig,
    LightRAGValidationError,
)

pytestmark = pytest.mark.offline


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeWorkspace:
    def __init__(self) -> None:
        # name -> {"doc_id", "status", "sha256"}
        self.records: dict[str, dict[str, Any]] = {}
        self.input_dir: set[str] = set()
        self.events: list[tuple[str, Any]] = []
        # Pipeline answers before anything else happens; the last repeats.
        self.pipeline: list[dict[str, Any]] = [{"busy": False}]
        # "ok", "keep_file", "not_allowed", "busy_forever", "busy_once"
        self.delete_mode = "ok"
        self.max_check_files = 1000
        self._pending_deletion: list[str] | None = None

    def add(self, name: str, status: str, data: bytes = b"") -> None:
        self.records[name] = {
            "doc_id": f"doc-{name}",
            "status": status,
            "sha256": _sha(data),
        }

    def _state(self, entry: dict[str, Any]) -> dict[str, Any]:
        name = entry["name"]
        record = self.records.get(name)
        if record is None:
            state = "pending_file" if name in self.input_dir else "new"
            return {"name": name, "state": state}
        common = {
            "name": name,
            "doc_id": record["doc_id"],
            "doc_status": record["status"],
            "track_id": f"track-{name}",
        }
        if record["status"] == "failed":
            return {**common, "state": "failed"}
        if record["status"] != "processed":
            return {**common, "state": "in_progress"}
        same = record["sha256"] == entry["sha256"]
        return {
            **common,
            "state": "unchanged" if same else "changed",
            "basis": "recorded",
        }

    def app(self) -> web.Application:
        async def source_check(request: web.Request) -> web.Response:
            body = await request.json()
            files = body["files"]
            self.events.append(("source_check", [f["name"] for f in files]))
            if len(files) > self.max_check_files:
                return web.json_response(
                    {
                        "detail": (
                            f"A source check may name at most {self.max_check_files} "
                            "files (SOURCE_CHECK_MAX_FILES)"
                        )
                    },
                    status=422,
                )
            return web.json_response({"files": [self._state(f) for f in files]})

        async def pipeline_status(_request: web.Request) -> web.Response:
            self.events.append(("pipeline_status", None))
            if self._pending_deletion is not None:
                # The deletion holds the pipeline for one poll, then finishes.
                doc_ids, self._pending_deletion = self._pending_deletion, None
                self._finish_deletion(doc_ids)
                return web.json_response({"busy": True, "destructive_busy": True})
            state = self.pipeline.pop(0) if len(self.pipeline) > 1 else self.pipeline[0]
            return web.json_response(
                {**state, "latest_message": "Deletion completed: 2 documents"}
            )

        async def delete_document(request: web.Request) -> web.Response:
            body = await request.json()
            self.events.append(("delete", body))
            mode = self.delete_mode
            if mode == "busy_once":
                self.delete_mode = "ok"
            if mode in ("busy_once", "busy_forever"):
                return web.json_response(
                    {"status": "busy", "message": "busy", "doc_id": ""}
                )
            if mode == "not_allowed":
                return web.json_response(
                    {"status": "not_allowed", "message": "nope", "doc_id": ""}
                )
            if mode == "http_500":
                return web.json_response({"detail": "storage down"}, status=500)
            self._pending_deletion = list(body["doc_ids"])
            return web.json_response(
                {"status": "deletion_started", "message": "started", "doc_id": ""}
            )

        async def upload(request: web.Request) -> web.Response:
            reader = await request.multipart()
            part = await reader.next()
            data = await part.read()
            name = part.filename
            self.events.append(("upload", name))
            if name in self.records or name in self.input_dir:
                return web.json_response(
                    {"detail": f"Document storage already contains '{name}'"},
                    status=409,
                )
            # Processed at once, so a second sync sees it as unchanged.
            self.add(name, "processed", data)
            return web.json_response(
                {"status": "success", "message": "ok", "track_id": f"up-{name}"}
            )

        async def types(_request: web.Request) -> web.Response:
            self.events.append(("types", None))
            return web.json_response(
                {"supported_extensions": [".txt", ".md"], "engines": {}}
            )

        app = web.Application()
        app.router.add_post("/documents/source_check", source_check)
        app.router.add_get("/documents/pipeline_status", pipeline_status)
        app.router.add_delete("/documents/delete_document", delete_document)
        app.router.add_post("/documents/upload", upload)
        app.router.add_get("/documents/supported_file_types", types)
        return app

    def _finish_deletion(self, doc_ids: list[str]) -> None:
        for name, record in list(self.records.items()):
            if record["doc_id"] in doc_ids:
                del self.records[name]
                if self.delete_mode == "keep_file":
                    self.input_dir.add(name)

    def calls(self, kind: str) -> list[Any]:
        return [payload for event, payload in self.events if event == kind]


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


async def _sync(workspace: FakeWorkspace, argv: list[str]):
    clock = _FakeClock()
    async with TestServer(workspace.app()) as server:
        config = LightRAGClientConfig(base_url=f"http://{server.host}:{server.port}")
        async with LightRAGClient(config) as client:
            args = build_parser().parse_args(["documents", "sync", *argv])
            return await dispatch_command(
                client, args, stderr=io.StringIO(), sleep=clock.sleep, clock=clock
            )


def _by_name(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in payload["files"]}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "kb"
    (root / "sub").mkdir(parents=True)
    (root / "new.txt").write_bytes(b"brand new")
    (root / "same.txt").write_bytes(b"same bytes")
    (root / "sub" / "changed.txt").write_bytes(b"edited bytes")
    (root / "failed.txt").write_bytes(b"retry me")
    (root / "busy.txt").write_bytes(b"still indexing")
    (root / "pending.txt").write_bytes(b"waits for a scan")
    (root / "image.xyz").write_bytes(b"not accepted")
    (root / ".hidden.txt").write_bytes(b"never synced")
    return root


def _workspace_for(folder: Path) -> FakeWorkspace:
    ws = FakeWorkspace()
    ws.add("same.txt", "processed", b"same bytes")
    ws.add("changed.txt", "processed", b"old bytes")
    ws.add("failed.txt", "failed", b"retry me")
    ws.add("busy.txt", "pending", b"still indexing")
    ws.input_dir.add("pending.txt")
    # Busy at first: the sync must wait for idle before it deletes.
    ws.pipeline = [{"busy": True, "job_name": "indexing"}, {"busy": False}]
    return ws


async def test_sync_deletes_changed_once_confirms_then_uploads(folder):
    ws = _workspace_for(folder)

    outcome = await _sync(ws, [str(folder)])

    # Exactly one deletion, for the changed and the failed document, with the
    # source file removed and the LLM cache kept.
    assert ws.calls("delete") == [
        {
            "doc_ids": ["doc-changed.txt", "doc-failed.txt"],
            "delete_file": True,
            "delete_llm_cache": False,
        }
    ]
    kinds = [event for event, _ in ws.events]
    delete_at = kinds.index("delete")
    # It waited for idle before deleting (busy, then idle).
    assert kinds[:delete_at].count("pipeline_status") >= 2
    # Confirm before upload: the deleted files are checked again after the
    # deletion finished, and every upload comes after that re-check.
    recheck_at = kinds.index("source_check", delete_at)
    assert sorted(ws.events[recheck_at][1]) == ["changed.txt", "failed.txt"]
    assert "pipeline_status" in kinds[delete_at:recheck_at]
    assert min(i for i, k in enumerate(kinds) if k == "upload") > recheck_at
    assert sorted(ws.calls("upload")) == ["changed.txt", "failed.txt", "new.txt"]

    files = _by_name(outcome.payload)
    assert files["new.txt"]["result"] == "uploaded"
    assert files["new.txt"]["track_id"] == "up-new.txt"
    assert files["changed.txt"]["result"] == "uploaded"
    assert files["changed.txt"]["action"] == "replace"
    assert files["changed.txt"]["file"].endswith("sub/changed.txt")
    assert files["same.txt"]["result"] == "unchanged"
    assert files["busy.txt"]["result"] == "skipped"
    assert files["pending.txt"]["result"] == "skipped"
    assert files["image.xyz"]["result"] == "ignored"
    assert ".hidden.txt" not in files
    # Two files were left out of step: non-zero exit.
    assert outcome.payload["in_step"] is False
    assert outcome.exit_code == 1

    # Running the sync again once the skipped files are dealt with is a no-op.
    ws.records["busy.txt"]["status"] = "processed"
    ws.records["busy.txt"]["sha256"] = _sha(b"still indexing")
    ws.input_dir.discard("pending.txt")
    ws.add("pending.txt", "processed", b"waits for a scan")
    ws.events.clear()
    again = await _sync(ws, [str(folder)])
    assert ws.calls("delete") == []
    assert ws.calls("upload") == []
    assert again.exit_code == 0
    assert again.payload["summary"] == {"ignored": 1, "unchanged": 6}


async def test_no_include_failed_skips_the_failed_document(folder):
    ws = _workspace_for(folder)

    outcome = await _sync(ws, ["--no-include-failed", str(folder)])

    assert ws.calls("delete")[0]["doc_ids"] == ["doc-changed.txt"]
    assert "failed.txt" not in ws.calls("upload")
    assert _by_name(outcome.payload)["failed.txt"]["result"] == "skipped"


async def test_dry_run_changes_nothing(folder):
    ws = _workspace_for(folder)

    outcome = await _sync(
        ws, ["--dry-run", str(folder / "new.txt"), str(folder / "sub")]
    )

    assert ws.calls("delete") == []
    assert ws.calls("upload") == []
    assert ws.calls("pipeline_status") == []
    files = _by_name(outcome.payload)
    assert files["new.txt"] == {
        "file": str(folder / "new.txt"),
        "name": "new.txt",
        "result": "planned",
        "state": "new",
        "action": "upload",
    }
    assert files["changed.txt"]["action"] == "replace"
    assert outcome.payload["dry_run"] is True
    assert outcome.exit_code == 0


@pytest.mark.parametrize(
    "mode, reason",
    [
        ("not_allowed", "refused (not_allowed)"),
        ("http_500", "the deletion request failed"),
    ],
)
async def test_a_refused_deletion_uploads_only_the_new_files(folder, mode, reason):
    ws = _workspace_for(folder)
    ws.delete_mode = mode

    outcome = await _sync(ws, [str(folder)])

    assert len(ws.calls("delete")) == 1
    assert ws.calls("upload") == ["new.txt"]
    files = _by_name(outcome.payload)
    assert files["changed.txt"]["result"] == "failed"
    assert reason in files["changed.txt"]["reason"]
    assert outcome.exit_code == 1


async def test_a_kept_source_file_is_reported_and_not_uploaded(folder):
    ws = _workspace_for(folder)
    ws.delete_mode = "keep_file"

    outcome = await _sync(ws, [str(folder / "sub" / "changed.txt")])

    assert ws.calls("upload") == []
    changed = _by_name(outcome.payload)["changed.txt"]
    assert changed["result"] == "failed"
    assert "input directory" in changed["reason"]
    assert "OLD" in changed["reason"]
    assert outcome.exit_code == 1


async def test_a_busy_deletion_is_retried_then_gives_up(folder):
    ws = _workspace_for(folder)
    ws.delete_mode = "busy_once"
    first = await _sync(ws, [str(folder / "sub" / "changed.txt")])
    assert len(ws.calls("delete")) == 2
    assert ws.calls("upload") == ["changed.txt"]
    assert first.exit_code == 0

    ws = _workspace_for(folder)
    ws.delete_mode = "busy_forever"
    outcome = await _sync(
        ws,
        ["--timeout", "20", "--interval", "5", str(folder / "sub" / "changed.txt")],
    )
    assert 1 < len(ws.calls("delete")) <= 5
    assert ws.calls("upload") == []
    changed = _by_name(outcome.payload)["changed.txt"]
    assert changed["result"] == "failed"
    assert "nothing was deleted" in changed["reason"]
    assert outcome.payload["deletion"]["status"] == "not_started"
    assert outcome.exit_code == 1


async def test_same_basename_twice_locally_is_skipped_and_not_sent(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "dup.txt").write_bytes(b"one")
    (tmp_path / "b" / "dup.txt").write_bytes(b"two")
    ws = FakeWorkspace()

    outcome = await _sync(ws, [str(tmp_path)])

    assert ws.calls("source_check") == []
    assert ws.calls("upload") == []
    assert [f["result"] for f in outcome.payload["files"]] == ["skipped", "skipped"]
    assert outcome.exit_code == 1


async def test_checks_are_split_when_the_server_limit_is_lower(tmp_path):
    for i in range(5):
        (tmp_path / f"f{i}.txt").write_bytes(f"body {i}".encode())
    ws = FakeWorkspace()
    ws.max_check_files = 2

    outcome = await _sync(ws, ["--dry-run", str(tmp_path)])

    sent = [names for names in ws.calls("source_check") if len(names) <= 2]
    assert sorted(n for names in sent for n in names) == [f"f{i}.txt" for i in range(5)]
    assert outcome.payload["summary"] == {"planned": 5}


@pytest.mark.parametrize(
    "files",
    [
        pytest.param([], id="empty"),
        pytest.param([{"name": "a.txt", "sha256": "0" * 63}], id="short-hash"),
        pytest.param([{"name": "", "sha256": "0" * 64}], id="blank-name"),
        pytest.param(
            [{"name": "a.txt", "sha256": "0" * 64, "size": -1}], id="neg-size"
        ),
    ],
)
async def test_source_check_validates_before_sending(files):
    client = LightRAGClient(LightRAGClientConfig(base_url="http://127.0.0.1:9"))
    with pytest.raises(LightRAGValidationError):
        await client.source_check(files)
    await client.close()
