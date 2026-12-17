# Graph edit journal: audit and undo manual graph edits

Manual graph edits (creating, editing, merging and deleting entities and
relations) change a knowledge base that queries read straight away, and until
now they left no record. A wrong merge or a mistyped description could only be
found by reading the graph, and fixed by hand. The graph edit journal records
each manual edit with the state it replaced, so you can see who-changed-what
history and undo an edit safely.

## Enabling it

The journal is off by default.

| Setting | Where | Default |
| --- | --- | --- |
| `GRAPH_EDIT_JOURNAL=true` | environment / `.env` (server and core) | `false` |
| `graph_edit_journal=True` | `LightRAG(...)` constructor | `False` |

## What is recorded

One entry per **successful** call of:

| Operation | Core method | REST route | Revertible |
| --- | --- | --- | --- |
| `create_entity` | `acreate_entity` | `POST /graph/entity/create` | yes |
| `edit_entity` | `aedit_entity` | `POST /graph/entity/edit` | yes, unless it renamed or merged |
| `delete_entity` | `adelete_by_entity` | `DELETE /graph/entity/delete` | yes |
| `create_relation` | `acreate_relation` | `POST /graph/relation/create` | yes |
| `edit_relation` | `aedit_relation` | `POST /graph/relation/edit` | yes |
| `delete_relation` | `adelete_by_relation` | `DELETE /graph/relation/delete` | yes |
| `merge_entities` | `amerge_entities` | `POST /graph/entities/merge` | no |
| `revert` | `arevert_graph_edit` | `POST /graph/edits/{id}/revert` | no |

A call that raises, or a deletion whose result is not `success`, writes no
entry. Document ingestion and deletion are not journaled: they are recorded by
`doc_status` and the per-document anchors.

Each entry is one JSON object:

```json
{
  "id": "1766012345678-3f2a9c01b7de",
  "timestamp": "2026-12-17T22:59:05.678000+00:00",
  "operation": "edit_entity",
  "target": {"entity": "Acme"},
  "request": {"entity_name": "Acme", "updated_data": {"description": "edited"}, "allow_rename": true, "allow_merge": false},
  "before": {"entity_type": "ORG", "description": "original", "source_id": "chunk-1", "file_path": "a.md"},
  "after": {"entity_type": "ORG", "description": "edited", "source_id": "chunk-1", "file_path": "a.md"},
  "revertible": true,
  "not_revertible_reason": null,
  "reverts": null,
  "reverted_by": null
}
```

- `before` / `after` hold the **editable fields** only: `entity_type`,
  `description`, `source_id`, `file_path` for an entity; `description`,
  `keywords`, `weight`, `source_id`, `file_path` for a relation. They are null
  where the object did not exist.
- A `delete_entity` entry's `before` also lists every relation the entity had
  (`{"entity_name", "entity", "relations": [{"source", "target", "state"}]}`),
  because deleting an entity deletes those relations too.
- A `merge_entities` entry's `before` maps each source entity and the target to
  its state; `after` is the merged target.
- `reverted_by` is computed when the journal is read: the id of the `revert`
  entry that undid this one.
- `id`s sort in time order.

## Reading the journal

```python
edits = await rag.aget_graph_edits(limit=20)                 # newest first
edits = await rag.aget_graph_edits(operation="delete_entity")
entry = await rag.aget_graph_edit(edit_id)
```

```bash
curl "http://localhost:9621/graph/edits?limit=20&operation=edit_entity"
curl "http://localhost:9621/graph/edits/<id>"
```

`GET /graph/edits` returns `{"enabled": <bool>, "edits": [...]}`. With the
journal off it returns `enabled: false` and an empty list.

## Undoing an edit

```python
revert_entry = await rag.arevert_graph_edit(edit_id)
```

```bash
curl -X POST "http://localhost:9621/graph/edits/<id>/revert"
```

The revert runs the inverse write through the same flows the public methods
use, so the graph, the vector stores and chunk tracking all change together:

| Journaled edit | Revert |
| --- | --- |
| `create_entity` | deletes the entity (refused while it has relations) |
| `edit_entity` | writes back every field that differs (a field the entity lacked before is written empty) |
| `delete_entity` | recreates the entity, then each of its relations |
| `create_relation` | deletes the relation |
| `edit_relation` | writes back every field that differs, `weight` and `source_id` in one edit |
| `delete_relation` | recreates the relation (both endpoints must exist) |

The revert is recorded as a `revert` entry whose `before` is the state it
replaced and `after` is the state it wrote.

### Conflict check

A revert **writes nothing** unless the graph still holds the state the edit
left behind: the entity or relation still exists with exactly the journaled
`after` fields (a deleted object must still be absent, and a deleted
relation's endpoints must still exist). Otherwise it raises
`GraphEditConflictError` (HTTP 409) naming what changed. This keeps a revert
from silently overwriting a later edit, whether made by hand or by a document
that was ingested since. To undo several edits of the same object, revert them
newest first.

| Refusal | Exception | HTTP |
| --- | --- | --- |
| unknown id, or journal off | `GraphEditNotFoundError` | 404 |
| merge, rename, revert, or already reverted | `GraphEditNotRevertibleError` | 400 |
| graph changed since the edit | `GraphEditConflictError` | 409 |
| admin write gate busy | `AdminWriteGateRefusedError` | 409 |

### Why merges and renames are not revertible

A merge rewrites the relations of every merged entity onto the target, unions
their chunk tracking and deletes the sources; a rename does the same for one
entity. Splitting them back needs to know which relation and which source chunk
came from which entity, after descriptions and weights were combined. The
journal records them so they can be audited, and reports
`not_revertible_reason` instead of offering an undo that could only be
approximate.

## Storage and consistency

The journal is an append-only JSON Lines file per workspace:
`WORKING_DIR/<workspace>/graph_edit_journal.jsonl` (or
`WORKING_DIR/graph_edit_journal.jsonl` for the empty workspace), created with
mode `0600`. Each entry is appended with one `write` call and `fsync`ed, so
workers of one server on the same host never interleave inside a line. A line
torn by a crash is skipped with a warning when read, and the next append starts
on a fresh line.

Accepted residues (see *Consistency without transactions* in `AGENTS.md`):

- **The journal write follows the graph write.** If it fails (disk full,
  permissions), the edit has still happened: the error is logged and the call
  returns its normal result, because reporting a durable write as failed would
  invite a retry of it. That edit then has no entry and cannot be reverted from
  the journal.
- **Snapshots are taken inside the admin write gate, but not under the
  per-entity keyed locks.** Where the gate does not serialize every admin write
  (any graph backend but NetworkX, unless chunk tracking is on OpenSearch), a
  concurrent edit of the same object, or a document ingested at the same time,
  can land between the snapshot and the edit, and the entry's `before` or
  `after` then includes it. The conflict check limits the damage: a revert
  whose `after` does not match the stored object refuses. A revert itself takes
  the workspace admin lock on every backend.
- **Reverting an entity deletion is not atomic.** Every precondition is checked
  before the first write, but if recreating a relation then fails, the entity
  and the relations restored before it stay and the error names how many were
  restored. Create the remaining relations by hand from the entry's `before`.
- **Fields outside the editable set are not restored.** `created_at` and the
  vector-store content are rebuilt by the create/edit flows rather than copied.
- **One file per host.** Servers that share one database workspace from
  different hosts each keep their own journal of the edits they served.
- **The file is not trimmed.** Each entry is a few hundred bytes; rotate or
  truncate it yourself if a long-lived workspace makes it large. Truncating it
  only drops history.
