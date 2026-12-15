"""Planning for ``lightrag documents sync``: which local files a workspace lacks.

The server identifies an uploaded document by its file's basename, so the plan
compares basenames (in Unicode NFC, because the server treats the NFC and NFD
spellings of a name as one). The plan is advisory: the server stays the
authority, and a file the plan calls new but the server refuses (for example a
parser-hinted name that maps to an existing document) is reported as that
file's upload error.

Standard library only: this package must never import ``lightrag``.
"""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping

from lightrag_cli.client import LightRAGValidationError

# The largest page ``/documents/paginated`` serves.
SERVER_PAGE_SIZE = 200
# The name the server records for a document without a source; no local file
# can correspond to it.
_PLACEHOLDER_NAME = "unknown_source"


@dataclass(frozen=True)
class LocalFile:
    """A candidate file: its path on disk and its path relative to the root."""

    path: Path
    relative: str

    @property
    def key(self) -> str:
        return name_key(self.path.name)


@dataclass
class SyncPlan:
    """What a sync would do. Every list is sorted, so output is stable."""

    new: list[LocalFile] = field(default_factory=list)
    present: list[LocalFile] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    server_only: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        return {
            "new": len(self.new),
            "present": len(self.present),
            "conflicts": len(self.conflicts),
            "unsupported": len(self.unsupported),
            "server_only": len(self.server_only),
        }

    def as_payload(self) -> dict[str, Any]:
        return {
            "new": [f.relative for f in self.new],
            "present": [f.relative for f in self.present],
            "conflicts": self.conflicts,
            "unsupported": self.unsupported,
            "server_only": self.server_only,
        }


def name_key(name: str) -> str:
    """The comparison key for a document name: its NFC spelling."""
    return unicodedata.normalize("NFC", name)


def validate_sync_root(directory: str | Path) -> Path:
    """Check that ``directory`` is an existing directory, before any request."""
    root = Path(directory)
    try:
        is_dir = root.is_dir()
        exists = is_dir or root.exists()
    except OSError as exc:
        raise LightRAGValidationError(f"Cannot access {root}: {exc}") from exc
    if not exists:
        raise LightRAGValidationError(f"Directory not found: {root}")
    if not is_dir:
        raise LightRAGValidationError(f"Path is not a directory: {root}")
    return root


def collect_local_files(root: Path) -> list[LocalFile]:
    """Every regular file under ``root``, hidden files and folders excluded.

    Symlinked directories are not followed, so a link cycle cannot loop the
    walk. A directory that cannot be listed is an input error: a partial
    listing would plan uploads from an incomplete picture of the folder.
    """

    def fail(exc: OSError) -> None:
        raise LightRAGValidationError(f"Cannot list {exc.filename}: {exc.strerror}")

    found: list[LocalFile] = []
    for current, dirnames, filenames in os.walk(root, onerror=fail):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if name.startswith("."):
                continue
            path = Path(current) / name
            if not path.is_file():  # a socket, a FIFO or a dangling link
                continue
            found.append(LocalFile(path, path.relative_to(root).as_posix()))
    found.sort(key=lambda f: f.relative)
    return found


def plan_sync(
    local_files: Iterable[LocalFile],
    supported_extensions: Iterable[str],
    server_names: Iterable[str],
) -> SyncPlan:
    """Sort local files into new / present / conflicts / unsupported."""
    allowed = {ext.lower() for ext in supported_extensions}
    on_server = {name_key(n) for n in server_names}
    plan = SyncPlan()

    by_key: dict[str, list[LocalFile]] = {}
    for local in local_files:
        if local.path.suffix.lower() not in allowed:
            plan.unsupported.append(local.relative)
            continue
        by_key.setdefault(local.key, []).append(local)

    for key in sorted(by_key):
        group = by_key[key]
        if key in on_server:
            plan.present.extend(group)
        elif len(group) > 1:
            # Only one of them could ever be accepted, and picking one
            # silently would hide the others: upload none, report all.
            plan.conflicts.append({"name": key, "files": [f.relative for f in group]})
        else:
            plan.new.extend(group)

    plan.present.sort(key=lambda f: f.relative)
    plan.new.sort(key=lambda f: f.relative)
    plan.server_only = sorted(on_server - set(by_key))
    return plan


ListPage = Callable[..., Awaitable[Mapping[str, Any]]]


async def fetch_server_names(list_documents: ListPage) -> list[str]:
    """Every document name in the workspace, read page by page.

    Documents that change while the pages are read can be missed or seen
    twice; the server's own duplicate check covers what the plan gets wrong.
    """
    names: list[str] = []
    page = 1
    while True:
        raw = await list_documents(
            page=page,
            page_size=SERVER_PAGE_SIZE,
            sort_field="id",
            sort_direction="asc",
        )
        for doc in raw.get("documents") or []:
            if isinstance(doc, Mapping):
                name = doc.get("file_path")
                if isinstance(name, str) and name.strip() not in (
                    "",
                    _PLACEHOLDER_NAME,
                ):
                    names.append(name)
        pagination = raw.get("pagination") or {}
        if not pagination.get("has_next"):
            return names
        page += 1
