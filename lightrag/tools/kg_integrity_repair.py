#!/usr/bin/env python3
"""Offline KG integrity audit / recovery-anchor repair.

Installations that ingested documents BEFORE the write-ahead recovery anchors
landed may hold graph data that ``full_entities`` / ``full_relations`` do not
reference. Such contributions are invisible to the normal purge/retry
discovery path: deleting or reprocessing their document leaves orphan graph
objects behind.

This tool enumerates the whole graph (expensive — deliberately OFFLINE-only;
the ingestion/retry/delete/scan hot paths never do this), maps every node and
edge back to its owning documents via its chunk provenance → ``text_chunks`` →
``full_doc_id``, and:

- reads the graph through bounded iteration (``iter_labels`` /
  ``get_nodes_batch`` / ``iter_edges``) and keeps its per-object state in a
  private temporary SQLite file, so memory does not grow with the graph. A
  backend without bounded iteration is refused; there is no fallback to
  ``get_all_nodes`` / ``get_all_edges``;
- reports dangling edges and self-loops (the write paths rule both out, so
  either means a backend defect or hand-edited data). Report-only: never
  repaired;

- reports per-document anchor gaps (graph contributions missing from
  ``full_entities`` / ``full_relations``);
- reports irrecoverable orphans (contributions whose source chunks no longer
  exist, so no document can be determined);
- with ``apply=True``, unions the missing entries into the per-document
  anchor rows (using the same union helper the custom-chunk commit path
  uses) so purge/retry can discover them again. Orphans are only reported —
  removing graph data is left to an operator decision.

Usage (library — works with any configured backend combination):

    rag = LightRAG(...)
    await rag.initialize_storages()
    report = await audit_kg_integrity(rag)              # report only
    report = await audit_kg_integrity(rag, apply=True)  # repair anchors

Usage (CLI — opens the backends the server's environment names:
WORKING_DIR / WORKSPACE / LIGHTRAG_KV_STORAGE / LIGHTRAG_GRAPH_STORAGE /
LIGHTRAG_DOC_STATUS_STORAGE, read from ``.env`` in the current directory):

    python -m lightrag.tools.kg_integrity_repair [--apply] [--verbose]
"""

from __future__ import annotations

import argparse
import asyncio
import os
from typing import Any, Iterable

from lightrag.base import DocStatus
from lightrag.constants import DEFAULT_WORKING_DIR, GRAPH_FIELD_SEP
from lightrag.tools.export_graph import MAX_REPORTED_EXAMPLES, LabelSpool, _drain
from lightrag.utils import has_chunk_tracking_row, logger, make_relation_chunk_key


def _split_sources(record: dict[str, Any] | None) -> list[str]:
    raw = (record or {}).get("source_id") or ""
    return [chunk_id for chunk_id in raw.split(GRAPH_FIELD_SEP) if chunk_id]


def _union_ids(tracked: list[str] | None, graph_sources: list[str]) -> list[str]:
    """Order-preserving union of a tracking row and a graph ``source_id`` list.

    Both inputs are already flat id lists — the graph half was just split on
    ``GRAPH_FIELD_SEP`` by :func:`_split_sources`, the tracking half is a
    stored list — so this does not re-run the write-path normalization
    (``merge_source_ids``), which re-splits every element with a regex and
    costs several times the whole audit on a large graph. A joined element is
    still split, so a legacy or hand-written row cannot smuggle one in, and a
    non-string element is coerced rather than dropped, as ``merge_source_ids``
    does: dropping it would narrow the provenance this audit certifies.
    """
    merged: dict[str, None] = {}
    for source in (tracked or (), graph_sources):
        for chunk_id in source:
            if chunk_id is None:
                continue
            if not isinstance(chunk_id, str):
                chunk_id = str(chunk_id)
            parts = (
                chunk_id.split(GRAPH_FIELD_SEP)
                if GRAPH_FIELD_SEP in chunk_id
                else (chunk_id,)
            )
            for part in parts:
                part = part.strip()
                if part:
                    merged[part] = None
    return list(merged)


async def _read_chunk_tracking(
    storage, keys: list[str], batch_size: int
) -> dict[str, list[str]]:
    """Read a chunk-tracking namespace for ``keys``, keyed as given.

    Returns only rows that are present and structurally usable per
    :func:`has_chunk_tracking_row`; an absent or malformed row is omitted,
    leaving the caller with the graph ``source_id`` alone for that object.
    An unconfigured namespace yields an empty mapping.
    """
    if storage is None or not keys:
        return {}

    tracked: dict[str, list[str]] = {}
    for start in range(0, len(keys), batch_size):
        batch = keys[start : start + batch_size]
        rows = await storage.get_by_ids(batch)
        if len(rows) != len(batch):
            raise RuntimeError(
                f"chunk-tracking read returned {len(rows)} rows for "
                f"{len(batch)} keys; refusing to misattribute provenance"
            )
        for key, row in zip(batch, rows):
            if has_chunk_tracking_row(row):
                tracked[key] = row["chunk_ids"]
    return tracked


class _AuditSpool(LabelSpool):
    """``LabelSpool`` plus the audit's own on-disk state.

    Everything the scan accumulates per graph object lives here rather than
    in Python dicts, so the audit's memory is bounded by ``batch_size`` (plus
    the set of document ids) instead of growing with the graph:

    - ``edge_rows``: one row per stored edge (pair, tracking key, graph
      ``source_id``), so duplicate and reversed rows can be unioned per pair;
    - ``chunk_docs``: chunk id -> owning document (NULL when unresolvable),
      a cache so a chunk shared by many objects is read from ``text_chunks``
      once;
    - ``entity_docs`` / ``relation_docs``: the attributions the scan found,
      compared with the anchor rows one document at a time.
    """

    def __init__(self) -> None:
        super().__init__()
        self._db.executescript(
            """
            CREATE TABLE edge_rows (a TEXT NOT NULL, b TEXT NOT NULL,
                                    key TEXT NOT NULL, sources TEXT NOT NULL);
            CREATE INDEX edge_rows_pair ON edge_rows (a, b);
            CREATE TABLE chunk_docs (chunk TEXT PRIMARY KEY, doc TEXT);
            CREATE TABLE entity_docs (doc TEXT NOT NULL, name TEXT NOT NULL,
                                      PRIMARY KEY (doc, name)) WITHOUT ROWID;
            CREATE TABLE relation_docs (doc TEXT NOT NULL, a TEXT NOT NULL,
                                        b TEXT NOT NULL,
                                        PRIMARY KEY (doc, a, b)) WITHOUT ROWID;
            """
        )

    def add_edge_rows(self, rows: Iterable[tuple[str, str, str, str]]) -> None:
        self._db.executemany(
            "INSERT INTO edge_rows (a, b, key, sources) VALUES (?, ?, ?, ?)", rows
        )

    def shared_keys(self) -> dict[str, list[tuple[str, str]]]:
        """Tracking keys that several distinct pairs map to, with those pairs."""
        shared: dict[str, list[tuple[str, str]]] = {}
        for key, a, b in self._db.execute(
            "SELECT key, a, b FROM (SELECT DISTINCT key, a, b FROM edge_rows)"
            " WHERE key IN (SELECT key FROM (SELECT DISTINCT key, a, b FROM"
            " edge_rows) GROUP BY key HAVING COUNT(*) > 1) ORDER BY key, a, b"
        ):
            shared.setdefault(key, []).append((a, b))
        return shared

    def pair_batches(
        self, batch_size: int
    ) -> Iterable[list[tuple[tuple[str, str], str, list[str]]]]:
        """Distinct pairs in key order, each with its key and unioned sources."""
        # Endpoints are never empty (the scan skips such rows), so every pair
        # sorts after the empty one.
        last: tuple[str, str] = ("", "")
        while True:
            rows = self._db.execute(
                "SELECT a, b, key, group_concat(sources, ?) FROM edge_rows"
                " WHERE (a, b) > (?, ?) GROUP BY a, b ORDER BY a, b LIMIT ?",
                (GRAPH_FIELD_SEP, last[0], last[1], batch_size),
            ).fetchall()
            if not rows:
                return
            last = (rows[-1][0], rows[-1][1])
            yield [
                ((a, b), key, _union_ids(None, (sources or "").split(GRAPH_FIELD_SEP)))
                for a, b, key, sources in rows
            ]

    def cached_docs(self, chunk_ids: list[str]) -> dict[str, str | None]:
        found: dict[str, str | None] = {}
        for i in range(0, len(chunk_ids), 900):
            chunk = chunk_ids[i : i + 900]
            marks = ",".join("?" * len(chunk))
            found.update(
                self._db.execute(
                    f"SELECT chunk, doc FROM chunk_docs WHERE chunk IN ({marks})",
                    chunk,
                )
            )
        return found

    def cache_docs(self, rows: Iterable[tuple[str, str | None]]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO chunk_docs (chunk, doc) VALUES (?, ?)", rows
        )

    def add_entity_docs(self, rows: Iterable[tuple[str, str]]) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO entity_docs (doc, name) VALUES (?, ?)", rows
        )

    def add_relation_docs(self, rows: Iterable[tuple[str, str, str]]) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO relation_docs (doc, a, b) VALUES (?, ?, ?)", rows
        )

    def entity_docs(self) -> Iterable[tuple[str, set[str]]]:
        """``(doc_id, names)`` per attributed document, one document at a time."""
        for (doc_id,) in self._db.execute(
            "SELECT DISTINCT doc FROM entity_docs ORDER BY doc"
        ).fetchall():
            yield (
                doc_id,
                {
                    name
                    for (name,) in self._db.execute(
                        "SELECT name FROM entity_docs WHERE doc = ?", (doc_id,)
                    )
                },
            )

    def relation_docs(self) -> Iterable[tuple[str, set[tuple[str, str]]]]:
        for (doc_id,) in self._db.execute(
            "SELECT DISTINCT doc FROM relation_docs ORDER BY doc"
        ).fetchall():
            yield (
                doc_id,
                {
                    (a, b)
                    for a, b in self._db.execute(
                        "SELECT a, b FROM relation_docs WHERE doc = ?", (doc_id,)
                    )
                },
            )


async def _resolve_docs(
    rag, spool: _AuditSpool, chunk_ids: set[str], batch_size: int
) -> dict[str, str]:
    """chunk_id -> full_doc_id for the resolvable ids of one batch.

    Each chunk is read from ``text_chunks`` at most once per audit: the
    answer, resolvable or not, is cached in the spool.
    """
    wanted = sorted(chunk_ids)
    known = spool.cached_docs(wanted)
    unknown = [c for c in wanted if c not in known]
    for start in range(0, len(unknown), batch_size):
        batch = unknown[start : start + batch_size]
        rows = await rag.text_chunks.get_by_ids(batch)
        resolved = [
            (
                chunk_id,
                row["full_doc_id"]
                if isinstance(row, dict) and row.get("full_doc_id")
                else None,
            )
            for chunk_id, row in zip(batch, rows)
        ]
        spool.cache_docs(resolved)
        known.update(resolved)
    return {chunk_id: doc for chunk_id, doc in known.items() if doc}


def _note(findings: dict[str, Any], kind: str, example: Any) -> None:
    """Count a report-only finding, keeping the first few as examples."""
    findings[f"{kind}_count"] += 1
    if len(findings[f"{kind}s"]) < MAX_REPORTED_EXAMPLES:
        findings[f"{kind}s"].append(example)


async def _scan_graph(rag, spool: _AuditSpool, batch_size: int) -> dict[str, Any]:
    """Attribute every graph object to its documents, one batch at a time.

    Three bounded passes, as ``lightrag-export-graph`` makes them: labels are
    drained into the spool first (closing the backend cursor before any node
    read), then node rows are read per spooled batch, then edges are streamed.
    The attributions land in the spool; the returned dict holds the counts,
    the orphans, the report-only findings and the attributed document ids.

    Provenance: chunk tracking outranks the graph ``source_id`` (capped by
    ``apply_source_ids_limit``), so each object's chunks are the UNION of its
    tracking row and every stored row's ``source_id``. A purge must not act
    on stale ids, but an audit only reports, and here a miss is the expensive
    error: a document whose chunks all fall outside the capped window would
    otherwise be certified as owning nothing. An id no longer resolvable
    through ``text_chunks`` costs nothing; it simply resolves to no document.
    """
    graph = rag.chunk_entity_relation_graph
    scan: dict[str, Any] = {
        "entities_total": 0,
        "relations_total": 0,
        "duplicate_entity_rows": 0,
        "vanished_entities": 0,
        "orphan_entities": [],
        "orphan_relations": [],
        "dangling_edge_count": 0,
        "dangling_edges": [],
        "self_loop_count": 0,
        "self_loops": [],
        "entity_doc_ids": set(),
        "relation_doc_ids": set(),
    }

    # Pass 1: labels. A label yielded twice is a node name stored as several
    # rows; get_nodes_batch returns one of them, so the scan cannot see the
    # others' source_id (see ``apply_withheld`` in audit_kg_integrity).
    async for labels in _drain(graph.iter_labels(batch_size)):
        scan["duplicate_entity_rows"] += spool.add(labels)

    # Pass 2: node rows, attributed batch by batch.
    for labels in spool.batches(batch_size):
        nodes = await graph.get_nodes_batch(labels)
        present = [label for label in labels if label in nodes]
        scan["vanished_entities"] += len(labels) - len(present)
        spool.mark_exported(present)
        scan["entities_total"] += len(present)
        tracked = await _read_chunk_tracking(
            getattr(rag, "entity_chunks", None), present, batch_size
        )
        sources = {
            name: _union_ids(tracked.get(name), _split_sources(nodes[name]))
            for name in present
        }
        chunk_to_doc = await _resolve_docs(
            rag, spool, {c for ids in sources.values() for c in ids}, batch_size
        )
        rows: list[tuple[str, str]] = []
        for name in present:
            docs = {chunk_to_doc[c] for c in sources[name] if c in chunk_to_doc}
            if not docs:
                scan["orphan_entities"].append(name)
            rows.extend((doc_id, name) for doc_id in docs)
            scan["entity_doc_ids"].update(docs)
        spool.add_entity_docs(rows)

    # Pass 3: edge rows. Every stored row is spooled, so duplicate and
    # reversed rows of one pair are unioned when the pairs are attributed.
    # Dangling edges and self-loops are report-only: the write paths rule
    # both out, so either means a backend defect or hand-edited data, and
    # neither is ever repaired here.
    async for edges in _drain(graph.iter_edges(batch_size)):
        rows4: list[tuple[str, str, str, str]] = []
        endpoints: set[str] = set()
        for edge in edges:
            src, tgt = edge.get("source"), edge.get("target")
            if not src or not tgt:
                continue
            src, tgt = str(src), str(tgt)
            endpoints.update((src, tgt))
            if src == tgt:
                _note(scan, "self_loop", src)
            a, b = sorted((src, tgt))
            rows4.append(
                (
                    a,
                    b,
                    make_relation_chunk_key(a, b),
                    GRAPH_FIELD_SEP.join(_split_sources(edge)),
                )
            )
        missing = endpoints - spool.exported_subset(endpoints)
        if missing:
            for a, b, _key, _sources in rows4:
                if a in missing or b in missing:
                    _note(scan, "dangling_edge", [a, b])
        spool.add_edge_rows(rows4)

    # A key shared by several pairs (an entity name contains the separator)
    # names one tracking row for all of them, which cannot say which edge a
    # chunk belongs to. Unioning it into each pair would attribute one edge
    # to another edge's document, so those pairs fall back to their own graph
    # ``source_id``: what the audit read before tracking was consulted.
    shared = spool.shared_keys()
    if shared:
        logger.warning(
            f"[kg-integrity] {len(shared)} relation tracking key(s) are "
            f"shared by several entity pairs (an entity name contains the field "
            f"separator); those relations are resolved from their graph "
            f"source_id only: {sorted(p for pairs in shared.values() for p in pairs)}"
        )

    for batch in spool.pair_batches(batch_size):
        scan["relations_total"] += len(batch)
        tracked = await _read_chunk_tracking(
            getattr(rag, "relation_chunks", None),
            sorted({key for _pair, key, _ids in batch if key not in shared}),
            batch_size,
        )
        sources = {
            pair: _union_ids(None if key in shared else tracked.get(key), ids)
            for pair, key, ids in batch
        }
        chunk_to_doc = await _resolve_docs(
            rag, spool, {c for ids in sources.values() for c in ids}, batch_size
        )
        rows3: list[tuple[str, str, str]] = []
        for pair, ids in sources.items():
            docs = {chunk_to_doc[c] for c in ids if c in chunk_to_doc}
            if not docs:
                scan["orphan_relations"].append(list(pair))
            rows3.extend((doc_id, *pair) for doc_id in docs)
            scan["relation_doc_ids"].update(docs)
        spool.add_relation_docs(rows3)

    return scan


async def audit_kg_integrity(
    rag,
    *,
    apply: bool = False,
    batch_size: int = 200,
) -> dict[str, Any]:
    """Audit (and optionally repair) per-document recovery-anchor coverage.

    Returns a report dict:

    - ``entities_total`` / ``relations_total``: graph object counts;
    - ``missing_entity_anchors`` / ``missing_relation_anchors``:
      ``{doc_id: [entity_name | [src, tgt], ...]}`` contributions absent from
      the document's anchor row (an empty list denotes an empty row that is
      missing or unusable on a side the document contributed nothing to);
    - ``orphan_entities`` / ``orphan_relations``: contributions with no
      resolvable source chunk (reported, never modified);
    - ``anchorless_docs``: documents with no anchor rows that own nothing in
      the graph — see below;
    - ``repaired_docs``: doc ids whose anchors were updated (``apply=True``);
    - ``dangling_edge_count`` / ``dangling_edges`` and ``self_loop_count`` /
      ``self_loops``: report-only findings (the first 20 as examples), never
      repaired;
    - ``duplicate_entity_rows`` / ``vanished_entities``: node rows the
      bounded scan could not read (a name stored as several rows, a node
      deleted between passes). Either one sets ``apply_withheld`` to the
      reason, and then nothing is written: every anchor write asserts that
      the scan saw the document's whole contribution.

    **Certifying absence.** A document can legitimately own nothing in the
    graph — ``skip_kg`` (``process_options`` ``'!'``) skips extraction and the
    merge entirely, so no anchor rows are ever written. A purge now
    needs a positive recovery proof, and for such a document written before
    the ``kg_write_state`` marker existed there is none: it has no anchors, and
    it never appears in the graph scan above, so anchor repair has nothing to
    rebuild from and the document would be permanently undeletable.

    This audit is the one place that CAN settle it. It enumerates the whole
    graph — something the hot paths deliberately never do — and resolves each
    object's provenance from its chunk-tracking row unioned with the graph
    ``source_id``, so the scan sees the authoritative chunk list rather than
    the capped view. A document the scan attributes nothing to is therefore not merely unproven but *proven empty*.
    With ``apply=True`` those documents get written empty anchor rows, which
    is simply the truth about them and restores the normal ``anchors`` proof.
    """
    spool = _AuditSpool()
    try:
        scan = await _scan_graph(rag, spool, batch_size)

        # Compare with the stored anchor rows, one document at a time.
        missing_entity_anchors: dict[str, list[str]] = {}
        for doc_id, names in spool.entity_docs():
            row = await rag.full_entities.get_by_id(doc_id)
            anchored = set((row or {}).get("entity_names") or [])
            missing = sorted(names - anchored)
            if missing:
                missing_entity_anchors[doc_id] = missing

        missing_relation_anchors: dict[str, list[list[str]]] = {}
        for doc_id, pairs in spool.relation_docs():
            row = await rag.full_relations.get_by_id(doc_id)
            anchored = {tuple(p) for p in ((row or {}).get("relation_pairs") or [])}
            missing = sorted(pairs - anchored)
            if missing:
                missing_relation_anchors[doc_id] = [list(p) for p in missing]
    finally:
        spool.close()

    doc_entities: set[str] = scan["entity_doc_ids"]
    doc_relations: set[str] = scan["relation_doc_ids"]

    # A populated side was checked above. For each terminal document, check
    # row presence on the sides where the graph scan found no contributions.
    terminal_docs = await rag.doc_status.get_docs_by_statuses(
        [DocStatus.PROCESSED, DocStatus.FAILED], strict=True
    )
    # A repair already scheduled for missing names or pairs writes both rows.
    unchecked_docs = (
        terminal_docs.keys()
        - missing_entity_anchors.keys()
        - missing_relation_anchors.keys()
    )
    missing_empty_entities = await _missing_anchor_rows(
        rag.full_entities,
        "entity_names",
        unchecked_docs - doc_entities,
        batch_size,
    )
    missing_empty_relations = await _missing_anchor_rows(
        rag.full_relations,
        "relation_pairs",
        unchecked_docs - doc_relations,
        batch_size,
    )
    for doc_id in missing_empty_entities & doc_relations:
        missing_entity_anchors[doc_id] = []
    for doc_id in missing_empty_relations & doc_entities:
        missing_relation_anchors[doc_id] = []
    anchorless_docs = sorted(
        (missing_empty_entities | missing_empty_relations)
        - doc_entities
        - doc_relations
    )

    # Every write below asserts that the scan saw the document's WHOLE
    # contribution (a created row, or an empty one, is a completeness claim).
    # A node name stored as several rows, or a node that vanished between the
    # label and node passes, breaks that premise, so nothing is written.
    apply_withheld = None
    if scan["duplicate_entity_rows"] or scan["vanished_entities"]:
        apply_withheld = (
            f"{scan['duplicate_entity_rows']} entity name(s) stored as several "
            f"rows and {scan['vanished_entities']} entity row(s) gone between "
            f"passes; the node scan is not complete, so no anchor is written. "
            f"Stop writers (and fix duplicate node rows) and run again."
        )
        if apply:
            logger.warning(f"[kg-integrity] --apply withheld: {apply_withheld}")
            apply = False

    repaired_docs: list[str] = []
    if apply and (missing_entity_anchors or missing_relation_anchors):
        for doc_id in sorted(
            set(missing_entity_anchors) | set(missing_relation_anchors)
        ):
            # The completed scan attributes every graph object, so these are
            # the document's whole candidate set: a missing row may be created.
            await rag._union_doc_recovery_anchors(
                doc_id,
                missing_entity_anchors.get(doc_id, []),
                [tuple(p) for p in missing_relation_anchors.get(doc_id, [])],
                allow_create=True,
            )
            repaired_docs.append(doc_id)
        logger.info(
            f"[kg-integrity] Repaired recovery anchors for {len(repaired_docs)} document(s)"
        )

    if apply and anchorless_docs:
        # Empty rows, written through the same union helper: it upserts both
        # namespaces, so a document with no contributions ends up with the
        # present-and-empty pair that IS the normal proof for one.
        for doc_id in anchorless_docs:
            await rag._union_doc_recovery_anchors(doc_id, [], [], allow_create=True)
            repaired_docs.append(doc_id)
        logger.info(
            f"[kg-integrity] Wrote empty recovery anchors for "
            f"{len(anchorless_docs)} document(s) with no graph contributions"
        )

    return {
        "entities_total": scan["entities_total"],
        "relations_total": scan["relations_total"],
        "missing_entity_anchors": missing_entity_anchors,
        "missing_relation_anchors": missing_relation_anchors,
        "orphan_entities": sorted(scan["orphan_entities"]),
        "orphan_relations": sorted(scan["orphan_relations"]),
        "anchorless_docs": anchorless_docs,
        "repaired_docs": sorted(set(repaired_docs)),
        "duplicate_entity_rows": scan["duplicate_entity_rows"],
        "vanished_entities": scan["vanished_entities"],
        "dangling_edge_count": scan["dangling_edge_count"],
        "dangling_edges": scan["dangling_edges"],
        "self_loop_count": scan["self_loop_count"],
        "self_loops": scan["self_loops"],
        "apply_withheld": apply_withheld,
    }


async def _missing_anchor_rows(
    storage, field: str, doc_ids: set[str], batch_size: int
) -> set[str]:
    """Return the documents whose anchor row would not count as a purge proof.

    The test must match the purge's own (``_resolve_purge_recovery_proof``): a
    row counts only when it is a dict whose ``field`` is a list. A looser test
    would certify a row the purge still refuses, and the delete would stay
    blocked after the repair reported nothing to do.
    """
    candidates = sorted(doc_ids)
    missing = set()
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        rows = await storage.get_by_ids(batch)
        for doc_id, row in zip(batch, rows, strict=True):
            if not isinstance(row, dict) or not isinstance(row.get(field), list):
                missing.add(doc_id)
    return missing


def _print_report(report: dict[str, Any], verbose: bool) -> None:
    print(
        f"Graph: {report['entities_total']} entities, "
        f"{report['relations_total']} relations"
    )
    missing_docs = set(report["missing_entity_anchors"]) | set(
        report["missing_relation_anchors"]
    )
    print(f"Documents with anchor gaps: {len(missing_docs)}")
    print(
        f"Orphans (no resolvable source chunk): "
        f"{len(report['orphan_entities'])} entities, "
        f"{len(report['orphan_relations'])} relations"
    )
    print(
        f"Report-only: {report['dangling_edge_count']} dangling edges, "
        f"{report['self_loop_count']} self-loops"
    )
    if report["apply_withheld"]:
        print(f"Anchors NOT written: {report['apply_withheld']}")
    if report["repaired_docs"]:
        print(f"Repaired anchors for: {', '.join(report['repaired_docs'])}")
    if verbose:
        for doc_id, names in report["missing_entity_anchors"].items():
            if names:
                print(f"  {doc_id}: missing entity anchors: {names}")
            else:
                print(f"  {doc_id}: missing empty entity anchor row")
        for doc_id, pairs in report["missing_relation_anchors"].items():
            if pairs:
                print(f"  {doc_id}: missing relation anchors: {pairs}")
            else:
                print(f"  {doc_id}: missing empty relation anchor row")
        for name in report["orphan_entities"]:
            print(f"  orphan entity: {name}")
        for pair in report["orphan_relations"]:
            print(f"  orphan relation: {pair}")
        for pair in report["dangling_edges"]:
            print(f"  dangling edge: {pair}")
        for name in report["self_loops"]:
            print(f"  self-loop: {name}")


async def _async_main(apply: bool, verbose: bool) -> bool:
    import numpy as np

    from lightrag import LightRAG
    from lightrag.utils import (
        EmbeddingFunc,
        get_env_value,
        normalize_server_workspace,
    )

    async def _noop_llm(*args, **kwargs) -> str:
        raise RuntimeError("kg_integrity_repair never calls the LLM")

    async def _noop_embed(texts: list[str]) -> np.ndarray:
        raise RuntimeError("kg_integrity_repair never embeds")

    rag = LightRAG(
        working_dir=os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR),
        # The server sanitizes WORKSPACE; a raw name would open another namespace.
        workspace=normalize_server_workspace(os.getenv("WORKSPACE", "")) or "",
        # The constructor's defaults are file-backed: without the configured
        # backends the audit would open an empty local directory and report a
        # clean result against a server deployment. The audit reads and
        # writes no vectors, so no real vector store is opened.
        kv_storage=os.getenv("LIGHTRAG_KV_STORAGE", "JsonKVStorage"),
        graph_storage=os.getenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"),
        doc_status_storage=os.getenv(
            "LIGHTRAG_DOC_STATUS_STORAGE", "JsonDocStatusStorage"
        ),
        vector_storage="NoopVectorDBStorage",
        llm_model_func=_noop_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=get_env_value("EMBEDDING_DIM", 1024, int),
            max_token_size=8192,
            func=_noop_embed,
        ),
    )
    await rag.initialize_storages()
    try:
        # Printed first, so a run against the wrong target is visible.
        print(
            f"Auditing workspace {rag.workspace or '(default)'!r}: graph "
            f"{type(rag.chunk_entity_relation_graph).__name__}, KV "
            f"{type(rag.text_chunks).__name__}, doc status "
            f"{type(rag.doc_status).__name__}"
        )
        report = await audit_kg_integrity(rag, apply=apply)
        _print_report(report, verbose)
        return True
    finally:
        await rag.finalize_storages()


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=".env", override=False)
    parser = argparse.ArgumentParser(
        description="Audit (and optionally repair) LightRAG per-document "
        "recovery anchors (full_entities / full_relations)."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Union missing contributions into the anchor rows (default: report only)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print per-document details"
    )
    args = parser.parse_args()
    ok = asyncio.run(_async_main(apply=args.apply, verbose=args.verbose))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
