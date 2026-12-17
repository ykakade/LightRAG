"""Opt-in journal of manual knowledge-graph edits, and revert of journaled edits.

When ``LightRAG.graph_edit_journal`` is on (``GRAPH_EDIT_JOURNAL=true``), every
successful admin graph write -- ``acreate_entity``, ``aedit_entity``,
``acreate_relation``, ``aedit_relation``, ``adelete_by_entity``,
``adelete_by_relation`` and ``amerge_entities`` -- appends one entry with the
editable state of the objects it touched before and after the write.
``arevert_graph_edit`` undoes one entry, but only while the graph still holds
the state the entry left behind.

Design, entry format and accepted residues: docs/GraphEditJournal.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from lightrag.exceptions import (
    GraphEditConflictError,
    GraphEditNotFoundError,
    GraphEditNotRevertibleError,
)
from lightrag.utils import logger
from lightrag.utils_graph import (
    _ENTITY_DATA_FIELDS,
    _RELATION_DATA_FIELDS,
    resolve_entity_name_for_lookup,
)

JOURNAL_FILE_NAME = "graph_edit_journal.jsonl"

OP_CREATE_ENTITY = "create_entity"
OP_EDIT_ENTITY = "edit_entity"
OP_DELETE_ENTITY = "delete_entity"
OP_CREATE_RELATION = "create_relation"
OP_EDIT_RELATION = "edit_relation"
OP_DELETE_RELATION = "delete_relation"
OP_MERGE_ENTITIES = "merge_entities"
OP_REVERT = "revert"

ENTITY_FIELDS = tuple(_ENTITY_DATA_FIELDS)
RELATION_FIELDS = tuple(_RELATION_DATA_FIELDS)


def _state(data: dict[str, Any] | None, fields: tuple[str, ...]) -> dict | None:
    """The editable fields of a stored node or edge, in comparable form."""
    if data is None:
        return None
    state: dict[str, Any] = {}
    for key in fields:
        if key not in data or data[key] is None:
            continue
        value = data[key]
        if key == "weight":
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = str(value)
        else:
            value = str(value)
        state[key] = value
    return state


def entity_state(node: dict[str, Any] | None) -> dict | None:
    return _state(node, ENTITY_FIELDS)


def relation_state(edge: dict[str, Any] | None) -> dict | None:
    return _state(edge, RELATION_FIELDS)


async def snapshot_entity(graph, entity_name: str) -> tuple[str, dict | None]:
    """``(stored name, editable state or None)`` of the entity a name addresses."""
    name = await resolve_entity_name_for_lookup(graph, entity_name)
    if not isinstance(name, str):
        return name, None
    return name, entity_state(await graph.get_node(name))


async def snapshot_relation(
    graph, source_entity: str, target_entity: str
) -> tuple[str, str, dict | None]:
    """``(stored source, stored target, editable state or None)`` of a relation."""
    src = await resolve_entity_name_for_lookup(graph, source_entity)
    tgt = await resolve_entity_name_for_lookup(graph, target_entity)
    if not isinstance(src, str) or not isinstance(tgt, str):
        return src, tgt, None
    return src, tgt, relation_state(await graph.get_edge(src, tgt))


async def snapshot_entity_with_relations(graph, entity_name: str) -> dict | None:
    """The entity and every relation incident to it, for a delete's undo."""
    name, state = await snapshot_entity(graph, entity_name)
    if state is None:
        return None
    relations = []
    seen: set[frozenset] = set()
    for src, tgt in await graph.get_node_edges(name) or []:
        key = frozenset((src, tgt))
        if key in seen:
            continue
        seen.add(key)
        relations.append(
            {
                "source": src,
                "target": tgt,
                "state": relation_state(await graph.get_edge(src, tgt)),
            }
        )
    return {"entity_name": name, "entity": state, "relations": relations}


class GraphEditJournal:
    """Append-only JSON Lines file of graph edits for one workspace.

    One entry per line, appended with a single ``write`` call so concurrent
    writers in other processes on the same host never interleave inside a
    line. A line a crash left torn is skipped (with a warning) when read.
    """

    def __init__(self, path: str):
        self.path = path

    @classmethod
    def for_workspace(cls, working_dir: str, workspace: str) -> "GraphEditJournal":
        directory = os.path.join(working_dir, workspace) if workspace else working_dir
        return cls(os.path.join(directory, JOURNAL_FILE_NAME))

    def _append_sync(self, line: str) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            data = line.encode("utf-8")
            size = os.fstat(fd).st_size
            # A crash can leave a torn last line; start on a fresh line so this
            # entry is not glued to it and lost with it. O_APPEND still sends
            # the write to the end whatever this seek did.
            if size:
                os.lseek(fd, size - 1, os.SEEK_SET)
                if os.read(fd, 1) != b"\n":
                    data = b"\n" + data
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)

    def _read_sync(self) -> list[dict]:
        try:
            with open(self.path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except FileNotFoundError:
            return []
        entries = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    f"Graph edit journal: skipping unreadable line {number} "
                    f"of {self.path}"
                )
                continue
            if isinstance(entry, dict) and "id" in entry:
                entries.append(entry)
        return entries

    async def append(self, entry: dict) -> None:
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
        await asyncio.to_thread(self._append_sync, line)

    async def entries(self) -> list[dict]:
        """Every entry, oldest first, each with ``reverted_by`` filled in."""
        entries = await asyncio.to_thread(self._read_sync)
        reverted_by = {
            e["reverts"]: e["id"] for e in entries if e.get("operation") == OP_REVERT
        }
        for entry in entries:
            entry["reverted_by"] = reverted_by.get(entry["id"])
        return entries

    async def list(
        self, *, limit: int = 50, operation: str | None = None
    ) -> list[dict]:
        """The newest ``limit`` entries, newest first."""
        entries = await self.entries()
        if operation:
            entries = [e for e in entries if e.get("operation") == operation]
        return list(reversed(entries))[: max(limit, 0)]

    async def get(self, edit_id: str) -> dict:
        for entry in await self.entries():
            if entry["id"] == edit_id:
                return entry
        raise GraphEditNotFoundError(f"Graph edit '{edit_id}' is not in the journal")


def new_entry(
    operation: str,
    *,
    target: dict,
    request: dict,
    before: Any,
    after: Any,
    not_revertible_reason: str | None = None,
    reverts: str | None = None,
) -> dict:
    now = time.time()
    return {
        "id": f"{int(now * 1000):013d}-{uuid.uuid4().hex[:12]}",
        "timestamp": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "operation": operation,
        "target": target,
        "request": request,
        "before": before,
        "after": after,
        "revertible": not_revertible_reason is None,
        "not_revertible_reason": not_revertible_reason,
        "reverts": reverts,
    }


async def record(journal: GraphEditJournal, entry: dict) -> None:
    """Append ``entry``; a failure is logged, never raised.

    The graph write it describes is already durable, and reporting it as
    failed would invite a retry of a write that happened.
    """
    try:
        await journal.append(entry)
    except Exception as exc:  # noqa: BLE001 -- see docstring
        logger.error(
            f"Graph edit journal: could not record {entry['operation']} "
            f"{entry['target']} in {journal.path}: {exc}"
        )


def _changed_fields(before: dict, after: dict) -> dict:
    """The update that turns ``after`` back into ``before``.

    A field ``before`` lacked is written empty: no edit path removes a field.
    """
    update: dict[str, Any] = {}
    for key in set(before) | set(after):
        if before.get(key) == after.get(key):
            continue
        update[key] = before[key] if key in before else ""
    return update


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GraphEditConflictError(message)


async def revert(rag, journal: GraphEditJournal, edit_id: str) -> dict:
    """Undo one journal entry. The caller holds ``rag._admin_write_gate``.

    Verifies that the graph still holds the entry's ``after`` state before it
    writes anything (``GraphEditConflictError`` otherwise), then performs the
    inverse write through the same ``utils_graph`` flows the public methods
    use, and records it as a ``revert`` entry. Returns that entry.
    """
    from lightrag import utils_graph as ug

    entry = await journal.get(edit_id)
    if entry.get("reverted_by"):
        raise GraphEditNotRevertibleError(
            f"Graph edit '{edit_id}' was already reverted by '{entry['reverted_by']}'"
        )
    if not entry.get("revertible"):
        raise GraphEditNotRevertibleError(
            f"Graph edit '{edit_id}' ({entry['operation']}) cannot be reverted: "
            f"{entry.get('not_revertible_reason') or 'not revertible'}"
        )

    graph = rag.chunk_entity_relation_graph
    op = entry["operation"]
    before, after, target = entry["before"], entry["after"], entry["target"]
    common = {
        "chunk_entity_relation_graph": graph,
        "entities_vdb": rag.entities_vdb,
        "relationships_vdb": rag.relationships_vdb,
    }

    if op == OP_CREATE_ENTITY:
        name = target["entity"]
        current = entity_state(await graph.get_node(name))
        _require(current is not None, f"Entity '{name}' no longer exists")
        _require(current == after, f"Entity '{name}' changed after it was created")
        _require(
            not (await graph.get_node_edges(name)),
            f"Entity '{name}' now has relations; revert or delete them first",
        )
        result = await ug.adelete_by_entity(
            graph,
            rag.entities_vdb,
            rag.relationships_vdb,
            name,
            entity_chunks_storage=rag.entity_chunks,
            relation_chunks_storage=rag.relation_chunks,
        )
        _raise_if_failed(result)
        restored: Any = None
        revert_target = {"entity": name}
    elif op == OP_EDIT_ENTITY:
        name = target["entity"]
        current = entity_state(await graph.get_node(name))
        _require(current is not None, f"Entity '{name}' no longer exists")
        _require(current == after, f"Entity '{name}' changed after this edit")
        update = _changed_fields(before, after)
        if update:
            await ug.aedit_entity(
                entity_name=name,
                updated_data=update,
                allow_rename=False,
                allow_merge=False,
                entity_chunks_storage=rag.entity_chunks,
                relation_chunks_storage=rag.relation_chunks,
                **common,
            )
        restored = entity_state(await graph.get_node(name))
        revert_target = {"entity": name}
    elif op == OP_CREATE_RELATION:
        src, tgt = target["source"], target["target"]
        current = relation_state(await graph.get_edge(src, tgt))
        _require(current is not None, f"Relation '{src}'~'{tgt}' no longer exists")
        _require(
            current == after, f"Relation '{src}'~'{tgt}' changed after it was created"
        )
        result = await ug.adelete_by_relation(
            graph,
            rag.relationships_vdb,
            src,
            tgt,
            relation_chunks_storage=rag.relation_chunks,
        )
        _raise_if_failed(result)
        restored = None
        revert_target = {"source": src, "target": tgt}
    elif op == OP_EDIT_RELATION:
        src, tgt = target["source"], target["target"]
        current = relation_state(await graph.get_edge(src, tgt))
        _require(current is not None, f"Relation '{src}'~'{tgt}' no longer exists")
        _require(current == after, f"Relation '{src}'~'{tgt}' changed after this edit")
        update = _changed_fields(before, after)
        if update:
            await ug.aedit_relation(
                source_entity=src,
                target_entity=tgt,
                updated_data=update,
                relation_chunks_storage=rag.relation_chunks,
                **common,
            )
        restored = relation_state(await graph.get_edge(src, tgt))
        revert_target = {"source": src, "target": tgt}
    elif op == OP_DELETE_RELATION:
        src, tgt = target["source"], target["target"]
        _require(
            await graph.get_edge(src, tgt) is None,
            f"Relation '{src}'~'{tgt}' exists again",
        )
        for endpoint in (src, tgt):
            _require(
                await graph.has_node(endpoint), f"Entity '{endpoint}' no longer exists"
            )
        await ug.acreate_relation(
            source_entity=src,
            target_entity=tgt,
            relation_data=dict(before),
            before_create=rag._migrate_chunk_tracking_before_creation,
            relation_chunks_storage=rag.relation_chunks,
            **common,
        )
        restored = relation_state(await graph.get_edge(src, tgt))
        revert_target = {"source": src, "target": tgt}
    elif op == OP_DELETE_ENTITY:
        restored = await _restore_deleted_entity(rag, graph, before, common)
        revert_target = {"entity": before["entity_name"]}
    else:  # pragma: no cover - entries of other kinds are never revertible
        raise GraphEditNotRevertibleError(f"Unknown journaled operation '{op}'")

    revert_entry = new_entry(
        OP_REVERT,
        target=revert_target,
        request={"edit_id": edit_id, "operation": op},
        before=after,
        after=restored,
        not_revertible_reason="a revert is not itself revertible",
        reverts=edit_id,
    )
    await record(journal, revert_entry)
    revert_entry["reverted_by"] = None
    return revert_entry


async def _restore_deleted_entity(rag, graph, before: dict, common: dict) -> dict:
    """Recreate a deleted entity and the relations it had.

    Every precondition is checked before the first write. A relation that then
    fails to be recreated fails the revert loudly, naming what was restored;
    the entity and the relations restored before it stay (see the design doc).
    """
    from lightrag import utils_graph as ug

    name = before["entity_name"]
    _require(not await graph.has_node(name), f"Entity '{name}' exists again")
    for relation in before["relations"]:
        other = relation["target"] if relation["source"] == name else relation["source"]
        _require(
            await graph.has_node(other),
            f"Entity '{other}', the other end of a deleted relation, no longer exists",
        )

    await ug.acreate_entity(
        entity_name=name,
        entity_data=dict(before["entity"]),
        before_create=rag._migrate_chunk_tracking_before_creation,
        entity_chunks_storage=rag.entity_chunks,
        relation_chunks_storage=rag.relation_chunks,
        **common,
    )
    restored_relations = []
    for relation in before["relations"]:
        try:
            await ug.acreate_relation(
                source_entity=relation["source"],
                target_entity=relation["target"],
                relation_data=dict(relation["state"] or {}),
                before_create=rag._migrate_chunk_tracking_before_creation,
                relation_chunks_storage=rag.relation_chunks,
                **common,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Reverting the deletion of '{name}' restored the entity and "
                f"{len(restored_relations)} of {len(before['relations'])} "
                f"relations, then failed on '{relation['source']}'~"
                f"'{relation['target']}': {exc}"
            ) from exc
        restored_relations.append(
            {
                "source": relation["source"],
                "target": relation["target"],
                "state": relation_state(
                    await graph.get_edge(relation["source"], relation["target"])
                ),
            }
        )
    return {
        "entity_name": name,
        "entity": entity_state(await graph.get_node(name)),
        "relations": restored_relations,
    }


def _raise_if_failed(result) -> None:
    if getattr(result, "status", "success") != "success":
        raise RuntimeError(f"Revert failed: {getattr(result, 'message', result)}")
