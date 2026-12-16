#!/usr/bin/env python3
"""Score an extracted knowledge graph against a hand-labelled gold set.

The scorer reads a ``graph.jsonl`` written by ``lightrag-export-graph`` and a
gold file listing the entities and relations a careful reader would extract
from the same documents. It reports precision, recall and F1 for entities and
relations, entity-type accuracy, and the nodes that split one gold entity into
several (the case, dash and apostrophe variants that per-chunk extraction
produces).

See docs/ExtractionQualityEval.md for the gold format and the metrics.

It never calls an LLM, an embedding service, the API server or a storage
backend, so it runs in CI. Pass several graphs to compare extraction runs (for
example two chunkers, prompts or models) on the same gold set; the summary then
holds per-run metrics and the deltas against the first run.

Usage:
    python -m lightrag.evaluation.extraction_quality gold.json graph.jsonl
    python -m lightrag.evaluation.extraction_quality gold.json \
        baseline=run1/graph.jsonl candidate=run2/graph.jsonl \
        --file report.pdf --min relations.f1=0.6

Exit codes: ``0`` scored and every ``--min`` threshold holds, ``1`` a
threshold failed, ``2`` an input could not be read or is malformed.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

GOLD_FORMAT = "lightrag-extraction-gold"
GOLD_VERSION = 1
GRAPH_FORMAT = "lightrag-graph"
GRAPH_VERSION = 1
# Same separator as lightrag.constants.GRAPH_FIELD_SEP. Repeated here so the
# scorer imports nothing from the core package.
FIELD_SEP = "<SEP>"

METRIC_NAMES = (
    "entities.precision",
    "entities.recall",
    "entities.f1",
    "entities.type_accuracy",
    "relations.precision",
    "relations.recall",
    "relations.f1",
)

# Hyphen and dash look-alikes an LLM emits interchangeably with U+002D.
# NFKC already folds the full-width and small forms; these survive it.
_DASHES = re.compile("[‐‑‒–—―−]")
_APOSTROPHES = re.compile("[‘’ʼʻ′`´]")
_QUOTES = "\"'“”«»"
_WHITESPACE = re.compile(r"\s+")


class ExtractionEvalError(ValueError):
    """An input file is missing, unreadable or not in the expected shape."""


def normalize_name(name: str, mode: str = "normalized") -> str:
    """Return the key two entity names are compared on.

    ``exact`` compares names as stored, after trimming. ``normalized`` (the
    default) also applies NFKC, maps dash and apostrophe look-alikes to their
    ASCII forms, strips surrounding quotes, collapses whitespace and
    case-folds, so ``Sous‑lieutenant`` (U+2011) and ``sous-lieutenant`` match.
    """
    if mode == "exact":
        return name.strip()
    text = unicodedata.normalize("NFKC", name)
    text = _DASHES.sub("-", text)
    text = _APOSTROPHES.sub("'", text)
    text = _WHITESPACE.sub(" ", text).strip().strip(_QUOTES).strip()
    return text.casefold()


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


# ---------------------------------------------------------------- gold set


@dataclass
class GoldEntity:
    name: str
    type: str | None


@dataclass
class GoldSet:
    entities: list[GoldEntity]
    # normalized key (name or alias) -> index into ``entities``
    keys: dict[str, int]
    # unordered pairs of entity indexes
    relations: list[tuple[int, int]]
    files: list[str]
    match: str


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExtractionEvalError(f"{where} must be a non-empty string")
    return value


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ExtractionEvalError(f"{path}: cannot read: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ExtractionEvalError(f"{path}: not valid JSON: {exc}") from exc


def load_gold(path: Path, match: str = "normalized") -> GoldSet:
    """Read and validate a gold file.

    Every name and alias must normalize to a distinct key, and every relation
    endpoint must name a gold entity, so each predicted name resolves to at
    most one gold entity.
    """
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ExtractionEvalError(f"{path}: gold file must be a JSON object")
    if payload.get("format") != GOLD_FORMAT:
        raise ExtractionEvalError(f"{path}: format must be {GOLD_FORMAT!r}")
    if payload.get("version") != GOLD_VERSION:
        raise ExtractionEvalError(
            f"{path}: unsupported version {payload.get('version')!r}"
            f" (expected {GOLD_VERSION})"
        )

    raw_entities = payload.get("entities")
    if not isinstance(raw_entities, list) or not raw_entities:
        raise ExtractionEvalError(f"{path}: entities must be a non-empty list")

    entities: list[GoldEntity] = []
    keys: dict[str, int] = {}
    for index, raw in enumerate(raw_entities, start=1):
        where = f"{path}: entities[{index}]"
        if not isinstance(raw, dict):
            raise ExtractionEvalError(f"{where} must be an object")
        name = _require_str(raw.get("name"), f"{where}.name")
        entity_type = raw.get("type")
        if entity_type is not None:
            entity_type = _require_str(entity_type, f"{where}.type")
        aliases = raw.get("aliases", [])
        if not isinstance(aliases, list):
            raise ExtractionEvalError(f"{where}.aliases must be a list")
        entity_index = len(entities)
        entities.append(GoldEntity(name=name, type=entity_type))
        names = [name] + [
            _require_str(alias, f"{where}.aliases[{alias_index}]")
            for alias_index, alias in enumerate(aliases, start=1)
        ]
        for candidate in names:
            key = normalize_name(candidate, match)
            owner = keys.get(key)
            if owner is not None and owner != entity_index:
                raise ExtractionEvalError(
                    f"{where}: {candidate!r} matches gold entity"
                    f" {entities[owner].name!r} under --match {match}"
                )
            keys[key] = entity_index

    raw_relations = payload.get("relations", [])
    if not isinstance(raw_relations, list):
        raise ExtractionEvalError(f"{path}: relations must be a list")
    relations: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for index, raw in enumerate(raw_relations, start=1):
        where = f"{path}: relations[{index}]"
        if not isinstance(raw, dict):
            raise ExtractionEvalError(f"{where} must be an object")
        ends = []
        for end in ("source", "target"):
            value = _require_str(raw.get(end), f"{where}.{end}")
            entity_index = keys.get(normalize_name(value, match))
            if entity_index is None:
                raise ExtractionEvalError(
                    f"{where}.{end} {value!r} is not a gold entity name or alias"
                )
            ends.append(entity_index)
        if ends[0] == ends[1]:
            raise ExtractionEvalError(f"{where} links an entity to itself")
        pair = (min(ends), max(ends))
        if pair in seen_pairs:
            raise ExtractionEvalError(
                f"{where} repeats the relation between {entities[pair[0]].name!r}"
                f" and {entities[pair[1]].name!r} (relations are undirected)"
            )
        seen_pairs.add(pair)
        relations.append(pair)

    files = payload.get("files", [])
    if not isinstance(files, list):
        raise ExtractionEvalError(f"{path}: files must be a list")
    files = [
        _require_str(item, f"{path}: files[{i}]") for i, item in enumerate(files, 1)
    ]
    return GoldSet(entities, keys, relations, files, match)


# ---------------------------------------------------------- predicted graph


@dataclass
class PredictedGraph:
    # node id -> entity_type (may be None)
    nodes: dict[str, str | None] = field(default_factory=dict)
    edges: list[tuple[str, str]] = field(default_factory=list)
    out_of_scope_nodes: int = 0
    out_of_scope_edges: int = 0


def _file_paths(properties: dict[str, Any]) -> set[str]:
    value = properties.get("file_path")
    if not isinstance(value, str):
        return set()
    paths: set[str] = set()
    for part in value.split(FIELD_SEP):
        part = part.strip()
        if part:
            paths.add(part)
            paths.add(Path(part).name)
    return paths


def load_graph(path: Path, files: Sequence[str] = ()) -> PredictedGraph:
    """Read a ``lightrag-export-graph`` jsonl file.

    With ``files``, only nodes and edges whose ``file_path`` names one of them
    (full path or base name) are scored, so a gold set for some documents can
    be checked against a workspace that holds more.
    """
    scope = set(files)
    graph = PredictedGraph()
    try:
        handle = path.open(encoding="utf-8")
    except OSError as exc:
        raise ExtractionEvalError(f"{path}: cannot read: {exc}") from exc
    with handle:
        header_seen = False
        try:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                where = f"{path}:{line_number}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ExtractionEvalError(f"{where}: not valid JSON: {exc}")
                if not isinstance(record, dict):
                    raise ExtractionEvalError(f"{where}: line must be an object")
                kind = record.get("type")
                if not header_seen:
                    if (
                        kind != "header"
                        or record.get("format") != GRAPH_FORMAT
                        or record.get("version") != GRAPH_VERSION
                    ):
                        raise ExtractionEvalError(
                            f"{where}: expected a {GRAPH_FORMAT!r} version"
                            f" {GRAPH_VERSION} header (write it with"
                            " lightrag-export-graph --format jsonl)"
                        )
                    header_seen = True
                    continue
                properties = record.get("properties") or {}
                if not isinstance(properties, dict):
                    raise ExtractionEvalError(f"{where}: properties must be an object")
                in_scope = not scope or bool(_file_paths(properties) & scope)
                if kind == "node":
                    node_id = _require_str(record.get("id"), f"{where}: id")
                    if not in_scope:
                        graph.out_of_scope_nodes += 1
                        continue
                    entity_type = properties.get("entity_type")
                    graph.nodes[node_id] = (
                        entity_type if isinstance(entity_type, str) else None
                    )
                elif kind == "edge":
                    source = _require_str(record.get("source"), f"{where}: source")
                    target = _require_str(record.get("target"), f"{where}: target")
                    if not in_scope:
                        graph.out_of_scope_edges += 1
                        continue
                    graph.edges.append((source, target))
                else:
                    raise ExtractionEvalError(f"{where}: unknown type {kind!r}")
        except UnicodeDecodeError as exc:
            raise ExtractionEvalError(f"{path}: cannot read: {exc}") from exc
    if not header_seen:
        raise ExtractionEvalError(f"{path}: empty graph export")
    return graph


# ----------------------------------------------------------------- scoring


def _capped(items: Iterable[Any], limit: int) -> list[Any]:
    return sorted(items, key=str)[:limit] if limit >= 0 else sorted(items, key=str)


def score(
    gold: GoldSet,
    graph: PredictedGraph,
    *,
    max_examples: int = 20,
    near_miss_threshold: float = 0.85,
) -> dict[str, Any]:
    """Score one predicted graph against the gold set.

    Each gold entity is matched by at most one predicted node: further nodes
    that resolve to an already matched entity are reported as ``duplicates``
    and count against precision, because they split one entity's description
    and relations across nodes. Relations are undirected and are matched
    through the entity mapping, so an edge between two duplicate nodes of the
    right entities still counts.
    """
    node_to_gold: dict[str, int] = {}
    matched_by: dict[int, str] = {}
    duplicates: dict[int, list[str]] = {}
    spurious_nodes: list[str] = []
    for node_id in sorted(graph.nodes):
        entity_index = gold.keys.get(normalize_name(node_id, gold.match))
        if entity_index is None:
            spurious_nodes.append(node_id)
            continue
        node_to_gold[node_id] = entity_index
        if entity_index in matched_by:
            duplicates.setdefault(entity_index, [matched_by[entity_index]]).append(
                node_id
            )
        else:
            matched_by[entity_index] = node_id

    typed = 0
    typed_correct = 0
    type_mismatches = []
    for entity_index, node_id in matched_by.items():
        expected = gold.entities[entity_index].type
        if expected is None:
            continue
        typed += 1
        actual = graph.nodes[node_id]
        if actual is not None and actual.strip().casefold() == expected.casefold():
            typed_correct += 1
        else:
            type_mismatches.append(
                {
                    "entity": gold.entities[entity_index].name,
                    "expected": expected,
                    "predicted": actual,
                }
            )

    missed_entities = [
        entity.name
        for index, entity in enumerate(gold.entities)
        if index not in matched_by
    ]

    near_misses = []
    if near_miss_threshold <= 1:
        spurious_keys = {
            node_id: normalize_name(node_id, "normalized") for node_id in spurious_nodes
        }
        for index, entity in enumerate(gold.entities):
            if index in matched_by:
                continue
            target = normalize_name(entity.name, "normalized")
            best: tuple[float, str] | None = None
            for node_id, key in spurious_keys.items():
                ratio = difflib.SequenceMatcher(None, target, key).ratio()
                if ratio >= near_miss_threshold and (best is None or ratio > best[0]):
                    best = (ratio, node_id)
            if best is not None:
                near_misses.append(
                    {
                        "gold": entity.name,
                        "predicted": best[1],
                        "similarity": round(best[0], 4),
                    }
                )

    gold_pairs = set(gold.relations)
    matched_pairs: set[tuple[int, int]] = set()
    duplicate_edges = 0
    unresolved_edges = 0
    spurious_relations = []
    for source, target in graph.edges:
        ends = (node_to_gold.get(source), node_to_gold.get(target))
        if ends[0] is None or ends[1] is None:
            unresolved_edges += 1
            spurious_relations.append([source, target])
            continue
        pair = (min(ends), max(ends))
        if pair not in gold_pairs:
            spurious_relations.append([source, target])
        elif pair in matched_pairs:
            duplicate_edges += 1
        else:
            matched_pairs.add(pair)
    missed_relations = [
        [gold.entities[a].name, gold.entities[b].name]
        for a, b in gold.relations
        if (a, b) not in matched_pairs
    ]

    entity_precision = _ratio(len(matched_by), len(graph.nodes))
    entity_recall = _ratio(len(matched_by), len(gold.entities))
    relation_precision = _ratio(len(matched_pairs), len(graph.edges))
    relation_recall = _ratio(len(matched_pairs), len(gold.relations))

    def _round(value: float | None) -> float | None:
        return None if value is None else round(value, 4)

    return {
        "entities": {
            "gold": len(gold.entities),
            "predicted": len(graph.nodes),
            "matched": len(matched_by),
            "duplicate_nodes": sum(len(v) - 1 for v in duplicates.values()),
            "precision": _round(entity_precision),
            "recall": _round(entity_recall),
            "f1": _round(_f1(entity_precision, entity_recall)),
            "typed": typed,
            "type_accuracy": _round(_ratio(typed_correct, typed)),
        },
        "relations": {
            "gold": len(gold.relations),
            "predicted": len(graph.edges),
            "matched": len(matched_pairs),
            "duplicate_edges": duplicate_edges,
            "unresolved_endpoint_edges": unresolved_edges,
            "precision": _round(relation_precision),
            "recall": _round(relation_recall),
            "f1": _round(_f1(relation_precision, relation_recall)),
        },
        "scope": {
            "out_of_scope_nodes": graph.out_of_scope_nodes,
            "out_of_scope_edges": graph.out_of_scope_edges,
        },
        "examples": {
            "missed_entities": _capped(missed_entities, max_examples),
            "spurious_entities": _capped(spurious_nodes, max_examples),
            "duplicate_groups": _capped(
                (
                    {"gold": gold.entities[index].name, "nodes": nodes}
                    for index, nodes in duplicates.items()
                ),
                max_examples,
            ),
            "near_misses": _capped(near_misses, max_examples),
            "type_mismatches": _capped(type_mismatches, max_examples),
            "missed_relations": _capped(missed_relations, max_examples),
            "spurious_relations": _capped(spurious_relations, max_examples),
        },
    }


def metric_value(result: dict[str, Any], metric: str) -> float | None:
    section, name = metric.split(".", 1)
    return result[section][name]


def compare(results: Sequence[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Per-metric deltas of every run against the first one."""
    if len(results) < 2:
        return {}
    baseline_label, baseline = results[0]
    deltas: dict[str, Any] = {"baseline": baseline_label, "runs": {}}
    for label, result in results[1:]:
        run_deltas = {}
        for metric in METRIC_NAMES:
            before = metric_value(baseline, metric)
            after = metric_value(result, metric)
            run_deltas[metric] = (
                None if before is None or after is None else round(after - before, 4)
            )
        deltas["runs"][label] = run_deltas
    return deltas


# --------------------------------------------------------------------- CLI


def _parse_min(values: Sequence[str]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for value in values:
        metric, sep, raw = value.partition("=")
        metric = metric.strip()
        if not sep or metric not in METRIC_NAMES:
            raise ExtractionEvalError(
                f"--min {value!r}: expected METRIC=VALUE with METRIC one of "
                + ", ".join(METRIC_NAMES)
            )
        try:
            threshold = float(raw)
        except ValueError as exc:
            raise ExtractionEvalError(f"--min {value!r}: not a number") from exc
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ExtractionEvalError(f"--min {value!r}: must be between 0 and 1")
        thresholds[metric] = threshold
    return thresholds


def _parse_runs(values: Sequence[str]) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    labels: set[str] = set()
    for value in values:
        label, sep, raw_path = value.partition("=")
        if sep and label and raw_path and not Path(value).exists():
            path = Path(raw_path)
        else:
            # Unlabelled: name the run after the export directory, since
            # lightrag-export-graph always writes graph.jsonl.
            path = Path(value)
            label = path.parent.name if path.name == "graph.jsonl" else ""
            label = label or path.stem
        if label in labels:
            label = f"{label}#{len(runs) + 1}"
        labels.add(label)
        runs.append((label, path))
    return runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lightrag.evaluation.extraction_quality",
        description=(
            "Score graph.jsonl exports against a gold set of entities and"
            " relations. No LLM, embedding or storage calls."
        ),
    )
    parser.add_argument("gold", type=Path, help="gold file (lightrag-extraction-gold)")
    parser.add_argument(
        "graphs",
        nargs="+",
        metavar="[LABEL=]GRAPH",
        help="graph.jsonl from lightrag-export-graph; several are compared"
        " against the first",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=None,
        dest="files",
        metavar="NAME",
        help="score only nodes and edges whose file_path names NAME"
        " (repeatable; default: the gold file's 'files' list, else everything)",
    )
    parser.add_argument(
        "--match",
        choices=("normalized", "exact"),
        default="normalized",
        help="how names are compared (default: normalized)",
    )
    parser.add_argument(
        "--min",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="fail (exit 1) when a run scores below VALUE, e.g. entities.f1=0.7",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=20,
        help="names listed per diagnostic, -1 for all (default: 20)",
    )
    parser.add_argument(
        "--near-miss",
        type=float,
        default=0.85,
        help="similarity at which an unmatched node is shown as a near miss of a"
        " missed gold entity; above 1 disables (default: 0.85)",
    )
    parser.add_argument("--output", type=Path, help="also write the summary here")
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        thresholds = _parse_min(args.min)
        runs = _parse_runs(args.graphs)
        if args.output is not None:
            inputs = [args.gold, *(path for _, path in runs)]
            target = args.output.resolve()
            if any(path.resolve() == target for path in inputs):
                raise ExtractionEvalError("--output must not be one of the inputs")
        gold = load_gold(args.gold, args.match)
        files = args.files if args.files is not None else gold.files
        results = [
            (
                label,
                score(
                    gold,
                    load_graph(path, files),
                    max_examples=args.max_examples,
                    near_miss_threshold=args.near_miss,
                ),
            )
            for label, path in runs
        ]
    except ExtractionEvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    failures = []
    for label, result in results:
        for metric, threshold in thresholds.items():
            value = metric_value(result, metric)
            if value is None or value < threshold:
                failures.append(
                    {
                        "run": label,
                        "metric": metric,
                        "value": value,
                        "min": threshold,
                    }
                )

    summary: dict[str, Any] = {
        "gold": {
            "entities": len(gold.entities),
            "relations": len(gold.relations),
            "match": gold.match,
            "files": list(files),
        },
        "runs": {label: result for label, result in results},
    }
    deltas = compare(results)
    if deltas:
        summary["deltas"] = deltas
    summary["thresholds"] = {"min": thresholds, "failures": failures}
    summary["passed"] = not failures

    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output is not None:
        try:
            args.output.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.output}: {exc}", file=sys.stderr)
            return 2
    print(text)
    for failure in failures:
        print(
            f"threshold failed: {failure['run']} {failure['metric']}"
            f" = {failure['value']} < {failure['min']}",
            file=sys.stderr,
        )
    return 1 if failures else 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
