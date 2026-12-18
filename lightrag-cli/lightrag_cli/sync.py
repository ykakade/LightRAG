"""``lightrag documents sync``: bring a workspace in step with local files.

The flow follows HKUDS/LightRAG#5373:

1. **Plan.** Hash every local file (SHA-256, streamed) and ask the read-only
   ``POST /documents/source_check`` what the workspace holds for each name.
2. **Delete.** Files whose document is ``changed`` (or ``failed``) are deleted
   in ONE ``DELETE /documents/delete_document`` with ``delete_file=true`` and
   ``delete_llm_cache=false``, once the pipeline is idle. A ``busy`` answer is
   retried until the deadline.
3. **Confirm.** After the deletion finishes, those files are checked again.
   Only the ones that now read ``new`` are uploaded; anything else is reported.
4. **Upload.** Confirmed and originally ``new`` files go through
   ``POST /documents/upload``, a few at a time.
5. **Report.** One entry per file, and ``in_step`` is false when any file was
   not brought in step.

Every server step is either answered synchronously or confirmed by a re-check,
so running the sync again repairs an interrupted run: after the deletion the
changed files read ``new`` and are uploaded next time.

Standard library only (plus the client): this package must never import
``lightrag``.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence

from lightrag_cli import views
from lightrag_cli.client import (
    LightRAGAPIError,
    LightRAGClient,
    LightRAGConnectionError,
    LightRAGValidationError,
)

# What a ``source_check`` state means for the sync.
STATE_NEW = "new"
STATE_UNCHANGED = "unchanged"
STATE_CHANGED = "changed"
STATE_FAILED = "failed"
STATE_IN_PROGRESS = "in_progress"
STATE_PENDING_FILE = "pending_file"

# Per-file results in the report.
RESULT_UNCHANGED = "unchanged"
RESULT_UPLOADED = "uploaded"
RESULT_SKIPPED = "skipped"
RESULT_FAILED = "failed"
# Dry run only: what the sync would do.
RESULT_PLANNED = "planned"
# A file in a folder whose type the server does not accept.
RESULT_IGNORED = "ignored"

# The server's default SOURCE_CHECK_MAX_FILES. A server configured lower
# answers 422; the batch is then halved until it fits.
DEFAULT_CHECK_BATCH_SIZE = 1000
DEFAULT_UPLOAD_CONCURRENCY = 4
DEFAULT_SYNC_TIMEOUT_SECONDS = 1800.0
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
_HASH_READ_SIZE = 1024 * 1024

Sleep = Callable[[float], Awaitable[Any]]
Clock = Callable[[], float]
Progress = Callable[[str], None]


@dataclass(frozen=True)
class LocalFile:
    """A local file to sync: where it is, the name the server sees, its bytes."""

    path: Path
    display: str
    sha256: str = ""
    size: int = 0

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def key(self) -> str:
        return name_key(self.path.name)


@dataclass
class FileOutcome:
    """One line of the report."""

    file: str
    name: str
    result: str
    state: str | None = None
    action: str | None = None
    doc_id: str | None = None
    track_id: str | None = None
    reason: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class SyncReport:
    files: list[FileOutcome] = field(default_factory=list)
    dry_run: bool = False
    deletion: dict[str, Any] | None = None

    @property
    def in_step(self) -> bool:
        return not any(f.result in (RESULT_SKIPPED, RESULT_FAILED) for f in self.files)

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for outcome in self.files:
            counts[outcome.result] = counts.get(outcome.result, 0) + 1
        return dict(sorted(counts.items()))

    def as_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dry_run": self.dry_run,
            "in_step": self.in_step,
            "summary": self.summary(),
            "files": [f.as_payload() for f in self.files],
        }
        if self.deletion is not None:
            payload["deletion"] = self.deletion
        return payload


def name_key(name: str) -> str:
    """The comparison key for a file name: its NFC spelling."""
    return unicodedata.normalize("NFC", name)


def hash_file(path: Path) -> tuple[str, int]:
    """Stream the SHA-256 of ``path``; returns ``(hex digest, size)``."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(_HASH_READ_SIZE)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def collect_local_files(
    paths: Sequence[str | Path], supported_extensions: Iterable[str] | None
) -> tuple[list[LocalFile], list[str]]:
    """Expand ``paths`` into files. Returns ``(files, unsupported)``.

    A file named on the command line is always included (the server decides
    whether it accepts it). A directory is walked recursively; hidden files
    and folders are skipped, symlinked folders are not followed, and a file
    whose suffix the server does not accept is listed in ``unsupported``.
    A path that does not exist, or a folder that cannot be listed, is an input
    error raised before any request that changes data.
    """
    allowed = (
        {ext.lower() for ext in supported_extensions}
        if supported_extensions is not None
        else None
    )
    found: list[LocalFile] = []
    unsupported: list[str] = []

    def fail(exc: OSError) -> None:
        raise LightRAGValidationError(f"Cannot list {exc.filename}: {exc.strerror}")

    for raw in paths:
        root = Path(raw)
        try:
            is_dir = root.is_dir()
            is_file = not is_dir and root.is_file()
        except OSError as exc:
            raise LightRAGValidationError(f"Cannot access {root}: {exc}") from exc
        if is_file:
            found.append(LocalFile(root, str(raw)))
            continue
        if not is_dir:
            raise LightRAGValidationError(f"Not a file or directory: {root}")
        walked: list[LocalFile] = []
        for current, dirnames, filenames in os.walk(root, onerror=fail):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for filename in filenames:
                if filename.startswith("."):
                    continue
                path = Path(current) / filename
                if not path.is_file():  # a socket, a FIFO or a dangling link
                    continue
                display = path.as_posix()
                if allowed is not None and path.suffix.lower() not in allowed:
                    unsupported.append(display)
                    continue
                walked.append(LocalFile(path, display))
        walked.sort(key=lambda f: f.display)
        found.extend(walked)
    return found, sorted(unsupported)


def split_duplicate_names(
    files: Sequence[LocalFile],
) -> tuple[list[LocalFile], list[list[LocalFile]]]:
    """Separate files whose basename (NFC) is used by more than one local file.

    The server keys a document by its basename, so only one of them could ever
    be in the workspace; picking one silently would hide the others.
    """
    groups: dict[str, list[LocalFile]] = {}
    for local in files:
        groups.setdefault(local.key, []).append(local)
    unique = [g[0] for g in groups.values() if len(g) == 1]
    duplicates = [g for g in groups.values() if len(g) > 1]
    return unique, duplicates


class _Deadline:
    def __init__(self, clock: Clock, timeout: float | None) -> None:
        self._clock = clock
        self._end = None if timeout is None else clock() + timeout

    def remaining(self) -> float | None:
        return None if self._end is None else self._end - self._clock()

    def expired(self) -> bool:
        remaining = self.remaining()
        return remaining is not None and remaining <= 0


class SyncAborted(Exception):
    """A wait ran out or the workspace is fenced: replacements cannot proceed."""


class SourceSync:
    """One sync run against one server (one workspace)."""

    def __init__(
        self,
        client: LightRAGClient,
        *,
        include_failed: bool = True,
        timeout_seconds: float | None = DEFAULT_SYNC_TIMEOUT_SECONDS,
        interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        upload_concurrency: int = DEFAULT_UPLOAD_CONCURRENCY,
        check_batch_size: int = DEFAULT_CHECK_BATCH_SIZE,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
        progress: Progress | None = None,
    ) -> None:
        if timeout_seconds is not None and (
            not math.isfinite(timeout_seconds) or timeout_seconds <= 0
        ):
            raise LightRAGValidationError("--timeout must be a finite positive number")
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise LightRAGValidationError("--interval must be a finite positive number")
        if upload_concurrency < 1 or check_batch_size < 1:
            raise LightRAGValidationError("concurrency and batch size must be >= 1")
        self.client = client
        self.include_failed = include_failed
        self.timeout_seconds = timeout_seconds
        self.interval = interval_seconds
        self.upload_concurrency = upload_concurrency
        self.check_batch_size = check_batch_size
        self.sleep = sleep
        self.clock = clock
        self._progress = progress or (lambda _line: None)

    # -- server calls -------------------------------------------------------

    async def check(self, files: Sequence[LocalFile]) -> dict[str, dict[str, Any]]:
        """``source_check`` for ``files`` in batches; result keyed by NFC name."""
        results: dict[str, dict[str, Any]] = {}
        index = 0
        while index < len(files):
            batch = files[index : index + self.check_batch_size]
            try:
                raw = await self.client.source_check(
                    [
                        {"name": f.name, "sha256": f.sha256, "size": f.size}
                        for f in batch
                    ]
                )
            except LightRAGAPIError as exc:
                if (
                    exc.status == 422
                    and "SOURCE_CHECK_MAX_FILES" in exc.detail
                    and self.check_batch_size > 1
                ):
                    self.check_batch_size = max(1, self.check_batch_size // 2)
                    continue
                raise
            entries = raw.get("files") if isinstance(raw, Mapping) else None
            if not isinstance(entries, list) or len(entries) != len(batch):
                raise LightRAGAPIError(
                    200,
                    "source_check returned an unexpected number of entries",
                    "/documents/source_check",
                )
            for local, entry in zip(batch, entries):
                results[local.key] = dict(entry) if isinstance(entry, Mapping) else {}
            index += len(batch)
        return results

    async def wait_idle(self, deadline: _Deadline, what: str) -> Mapping[str, Any]:
        """Poll ``/documents/pipeline_status`` until idle; raise ``SyncAborted``."""
        while True:
            raw = await self.client.get_pipeline_status()
            if views.pipeline_is_fenced(raw):
                raise SyncAborted(
                    "the workspace is fenced pending recovery "
                    "(see `lightrag pipeline`); nothing was deleted"
                )
            if views.pipeline_is_idle(raw):
                return raw
            remaining = deadline.remaining()
            if remaining is not None and remaining < self.interval:
                raise SyncAborted(f"timed out waiting for an idle pipeline {what}")
            self._progress(f"waiting for an idle pipeline {what}")
            await self.sleep(self.interval)

    async def delete(self, doc_ids: list[str], deadline: _Deadline) -> dict[str, Any]:
        """One deletion for every changed document, retried while ``busy``."""
        while True:
            await self.wait_idle(deadline, "before deleting")
            raw = await self.client.delete_documents(
                doc_ids, delete_file=True, delete_llm_cache=False
            )
            status = raw.get("status") if isinstance(raw, Mapping) else None
            if status != "busy":
                return dict(raw)
            remaining = deadline.remaining()
            if remaining is not None and remaining < self.interval:
                raise SyncAborted(
                    "timed out retrying the deletion: the pipeline stayed busy; "
                    "nothing was deleted"
                )
            self._progress("deletion refused (pipeline busy); retrying")
            await self.sleep(self.interval)

    async def upload(self, files: Sequence[LocalFile]) -> dict[str, tuple[bool, Any]]:
        """Upload ``files`` a few at a time; ``{key: (ok, response or error)}``."""
        semaphore = asyncio.Semaphore(self.upload_concurrency)
        results: dict[str, tuple[bool, Any]] = {}

        async def one(local: LocalFile) -> None:
            async with semaphore:
                try:
                    response = await self.client.upload_file(local.path)
                except (
                    LightRAGAPIError,
                    LightRAGConnectionError,
                    LightRAGValidationError,
                ) as exc:
                    results[local.key] = (False, str(exc))
                else:
                    results[local.key] = (True, response)

        await asyncio.gather(*(one(f) for f in files))
        return results

    # -- the run ------------------------------------------------------------

    async def run(
        self,
        files: Sequence[LocalFile],
        *,
        dry_run: bool = False,
        unsupported: Sequence[str] = (),
    ) -> SyncReport:
        report = SyncReport(dry_run=dry_run)
        outcomes: dict[str, FileOutcome] = {}
        order: list[str] = []

        unique, duplicates = split_duplicate_names(files)
        for group in duplicates:
            others = ", ".join(f.display for f in group)
            for local in group:
                report.files.append(
                    FileOutcome(
                        file=local.display,
                        name=local.name,
                        result=RESULT_SKIPPED,
                        reason=(
                            "another local file has the same name "
                            f"({others}); the server keys documents by name"
                        ),
                    )
                )
        # A folder's files of a type the server does not accept are ignored,
        # not out of step: they never make the exit code non-zero.
        for display in unsupported:
            report.files.append(
                FileOutcome(
                    file=display,
                    name=Path(display).name,
                    result=RESULT_IGNORED,
                    reason="file type not accepted by the server",
                )
            )

        if not unique:
            return report

        self._progress(f"hashing {len(unique)} file(s)")
        hashed: list[LocalFile] = []
        for local in unique:
            try:
                sha256, size = await asyncio.to_thread(hash_file, local.path)
            except OSError as exc:
                report.files.append(
                    FileOutcome(
                        file=local.display,
                        name=local.name,
                        result=RESULT_FAILED,
                        reason=f"cannot read the local file: {exc}",
                    )
                )
                continue
            hashed.append(LocalFile(local.path, local.display, sha256, size))

        checked = await self.check(hashed) if hashed else {}
        to_upload: list[LocalFile] = []
        to_replace: list[LocalFile] = []
        for local in hashed:
            entry = checked.get(local.key, {})
            state = entry.get("state")
            outcome = FileOutcome(
                file=local.display,
                name=local.name,
                result=RESULT_UNCHANGED,
                state=state,
                doc_id=entry.get("doc_id"),
            )
            if state == STATE_NEW:
                outcome.action = "upload"
                to_upload.append(local)
            elif state == STATE_UNCHANGED:
                pass
            elif state == STATE_CHANGED or (
                state == STATE_FAILED and self.include_failed
            ):
                outcome.action = "replace"
                to_replace.append(local)
            elif state == STATE_FAILED:
                outcome.result = RESULT_SKIPPED
                outcome.reason = (
                    "the document is FAILED and --no-include-failed was given"
                )
            elif state == STATE_IN_PROGRESS:
                outcome.result = RESULT_SKIPPED
                outcome.reason = (
                    f"the document is still {entry.get('doc_status') or 'in progress'}; "
                    "sync again once it is processed"
                )
            elif state == STATE_PENDING_FILE:
                outcome.result = RESULT_SKIPPED
                outcome.reason = (
                    "a file of this name waits in the server's input directory "
                    "for a scan; scan or remove it, then sync again"
                )
            else:
                outcome.result = RESULT_FAILED
                outcome.reason = f"unexpected source_check state {state!r}"
            if outcome.action and dry_run:
                outcome.result = RESULT_PLANNED
            outcomes[local.key] = outcome
            order.append(local.key)

        self._progress(
            f"plan: {len(to_upload)} new, {len(to_replace)} to replace, "
            f"{sum(1 for k in order if outcomes[k].result == RESULT_UNCHANGED)} "
            "unchanged"
        )
        if dry_run:
            report.files.extend(outcomes[k] for k in order)
            return report

        deadline = _Deadline(self.clock, self.timeout_seconds)
        if to_replace:
            confirmed = await self._replace(to_replace, outcomes, deadline, report)
            to_upload.extend(confirmed)

        if to_upload:
            self._progress(f"uploading {len(to_upload)} file(s)")
            uploaded = await self.upload(to_upload)
            for local in to_upload:
                ok, value = uploaded[local.key]
                outcome = outcomes[local.key]
                if (
                    ok
                    and isinstance(value, Mapping)
                    and value.get("status") == "success"
                ):
                    outcome.result = RESULT_UPLOADED
                    outcome.track_id = value.get("track_id")
                else:
                    outcome.result = RESULT_FAILED
                    outcome.reason = (
                        f"upload failed: {value}"
                        if not ok
                        else f"upload not accepted: {value}"
                    )
        report.files.extend(outcomes[k] for k in order)
        return report

    async def _replace(
        self,
        to_replace: list[LocalFile],
        outcomes: dict[str, FileOutcome],
        deadline: _Deadline,
        report: SyncReport,
    ) -> list[LocalFile]:
        """Delete the changed documents once, confirm, return files to upload."""
        doc_ids = sorted(
            {outcomes[f.key].doc_id for f in to_replace if outcomes[f.key].doc_id}
        )

        def fail_all(reason: str) -> list[LocalFile]:
            for local in to_replace:
                outcome = outcomes[local.key]
                outcome.result = RESULT_FAILED
                outcome.reason = reason
            return []

        if not doc_ids:
            return fail_all("source_check named no document id to delete")
        self._progress(f"deleting {len(doc_ids)} changed document(s) in one deletion")
        try:
            deletion = await self.delete(doc_ids, deadline)
        except SyncAborted as exc:
            report.deletion = {"status": "not_started", "message": str(exc)}
            return fail_all(str(exc))
        except (LightRAGAPIError, LightRAGConnectionError) as exc:
            # The new files are still uploaded; the replacements are reported.
            # A request that timed out may still have started the deletion:
            # the next sync then sees these files as new.
            report.deletion = {"status": "error", "message": str(exc)}
            return fail_all(f"the deletion request failed: {exc}")
        report.deletion = deletion
        if deletion.get("status") != "deletion_started":
            return fail_all(
                f"the deletion was refused ({deletion.get('status')}): "
                f"{deletion.get('message')}"
            )
        try:
            final = await self.wait_idle(deadline, "for the deletion to finish")
        except (SyncAborted, LightRAGAPIError, LightRAGConnectionError) as exc:
            # The deletion may still finish: the next sync sees these files as
            # new and uploads them.
            return fail_all(
                f"{exc}; the deletion was started, so sync again to upload the "
                "files once it is over"
            )
        report.deletion = {**deletion, "latest_message": final.get("latest_message")}

        recheck = await self.check(to_replace)
        confirmed: list[LocalFile] = []
        for local in to_replace:
            outcome = outcomes[local.key]
            state = recheck.get(local.key, {}).get("state")
            if state == STATE_NEW:
                confirmed.append(local)
                continue
            if state == STATE_UNCHANGED:
                # Another writer uploaded these exact bytes meanwhile.
                outcome.result = RESULT_UNCHANGED
                outcome.action = None
                continue
            outcome.result = RESULT_FAILED
            if state == STATE_PENDING_FILE:
                outcome.reason = (
                    "the deletion kept the old source file in the server's input "
                    "directory, so the old document's graph contributions are gone "
                    "but its file remains and the next scan would ingest the OLD "
                    "bytes; remove or replace that file in INPUT_DIR, then sync again"
                )
            elif state in (STATE_CHANGED, STATE_FAILED):
                outcome.reason = (
                    "the document was not deleted; the deletion reported: "
                    f"{final.get('latest_message') or deletion.get('message')}"
                )
            else:
                outcome.reason = (
                    f"after the deletion the file reads {state!r}; not uploaded"
                )
        return confirmed
