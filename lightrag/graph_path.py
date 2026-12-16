"""Shortest path between two entities in the knowledge graph.

The search is a level-synchronous bidirectional breadth-first search over
``BaseGraphStorage.get_nodes_edges_batch``, so it runs on every graph backend
with one batched neighbour read per BFS level and side. Design notes, the
budget semantics and the measured cost against a one-sided search are in
``docs/design/EntityPathSearch.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from lightrag.base import BaseGraphStorage
from lightrag.types import KnowledgeGraphEdge, KnowledgeGraphNode

PathStatus = Literal["found", "not_connected", "depth_limit", "budget_exhausted"]

DEFAULT_MAX_DEPTH = 4
MAX_MAX_DEPTH = 10
DEFAULT_MAX_VISITED = 10_000


class EntityNotFoundError(ValueError):
    """An endpoint of the requested path is not a stored entity."""


# Frontier ids per get_nodes_edges_batch call, so one hub-heavy level does
# not become a single unbounded backend query.
NEIGHBOR_BATCH_SIZE = 500


@dataclass
class EntityPathResult:
    """Outcome of :func:`find_entity_path`.

    ``status`` is the only field a caller should branch on:

    * ``found`` -- ``path`` holds the entity ids from source to target and
      ``nodes`` / ``edges`` their stored records, in path order.
    * ``not_connected`` -- the search exhausted one side's component: no path
      of any length exists. This is a definite answer.
    * ``depth_limit`` -- no path of at most ``max_depth`` hops exists; a
      longer one may.
    * ``budget_exhausted`` -- the search stopped after discovering
      ``max_visited`` nodes; a path within ``max_depth`` may still exist.
    """

    source: str
    target: str
    status: PathStatus
    max_depth: int
    path: list[str] = field(default_factory=list)
    nodes: list[KnowledgeGraphNode] = field(default_factory=list)
    edges: list[KnowledgeGraphEdge] = field(default_factory=list)
    visited_nodes: int = 0
    expanded_nodes: int = 0
    neighbor_queries: int = 0

    @property
    def found(self) -> bool:
        return self.status == "found"

    @property
    def hops(self) -> int | None:
        return len(self.path) - 1 if self.path else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "found": self.found,
            "status": self.status,
            "hops": self.hops,
            "max_depth": self.max_depth,
            "path": list(self.path),
            "nodes": [n.model_dump() for n in self.nodes],
            "edges": [e.model_dump() for e in self.edges],
            "stats": {
                "visited_nodes": self.visited_nodes,
                "expanded_nodes": self.expanded_nodes,
                "neighbor_queries": self.neighbor_queries,
            },
        }


def _validate_limits(max_depth: int, max_visited: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise ValueError("max_depth must be an integer")
    if not 1 <= max_depth <= MAX_MAX_DEPTH:
        raise ValueError(f"max_depth must be between 1 and {MAX_MAX_DEPTH}")
    if isinstance(max_visited, bool) or not isinstance(max_visited, int):
        raise ValueError("max_visited must be an integer")
    if max_visited < 2:
        raise ValueError("max_visited must be at least 2")


async def _neighbors(
    graph: BaseGraphStorage, node_ids: list[str], stats: EntityPathResult
) -> dict[str, list[str]]:
    """Distinct neighbours of each id, sorted, self-loops dropped.

    ``get_node_edges`` does not promise the queried node comes first in each
    tuple, so the far endpoint is whichever side is not the queried node.
    """
    result: dict[str, list[str]] = {}
    for start in range(0, len(node_ids), NEIGHBOR_BATCH_SIZE):
        chunk = node_ids[start : start + NEIGHBOR_BATCH_SIZE]
        stats.neighbor_queries += 1
        edges_by_node = await graph.get_nodes_edges_batch(chunk)
        for node_id in chunk:
            far: set[str] = set()
            for src, tgt in edges_by_node.get(node_id) or []:
                other = tgt if src == node_id else src
                if other != node_id:
                    far.add(other)
            result[node_id] = sorted(far)
    return result


async def find_entity_path(
    graph: BaseGraphStorage,
    source: str,
    target: str,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_visited: int = DEFAULT_MAX_VISITED,
) -> EntityPathResult:
    """Find one shortest path (fewest hops) between two stored entities.

    Rules a caller must follow:

    * ``source`` and ``target`` are **stored** entity ids. Resolve user input
      first (``resolve_entity_name_for_lookup``) and check both exist; a
      missing id reads as an isolated node and reports ``not_connected``.
    * Relations are undirected, as everywhere else in LightRAG.
    * When several shortest paths exist, the one returned is deterministic
      for a given graph (neighbours are visited in sorted order and ties at
      the meeting node break by id), but it is not otherwise privileged.
    * The search is read-only and takes no lock. Run concurrently with an
      ingest it reads whatever each batch call sees.

    Raises ``ValueError`` for out-of-range limits; backend errors propagate.
    """
    _validate_limits(max_depth, max_visited)
    result = EntityPathResult(
        source=source, target=target, status="not_connected", max_depth=max_depth
    )

    if source == target:
        result.path = [source]
        result.visited_nodes = 1
        result.status = "found"
        await _fill_records(graph, result)
        return result

    # parent maps for each side; None marks the root.
    parents: list[dict[str, str | None]] = [{source: None}, {target: None}]
    depth: list[dict[str, int]] = [{source: 0}, {target: 0}]
    frontiers: list[list[str]] = [[source], [target]]
    levels = [0, 0]
    meeting: str | None = None

    while frontiers[0] and frontiers[1]:
        if levels[0] + levels[1] >= max_depth:
            result.status = "depth_limit"
            break
        if len(parents[0]) + len(parents[1]) >= max_visited:
            result.status = "budget_exhausted"
            break

        # Expand the smaller frontier: on a hub-heavy graph this is what keeps
        # the visited set far below a one-sided search's. On a tie, expand the
        # shallower side, so an isolated endpoint is seen to be one before the
        # depth limit is spent on the other side.
        side = min((0, 1), key=lambda s: (len(frontiers[s]), levels[s], s))
        other = 1 - side
        frontier = frontiers[side]
        neighbors = await _neighbors(graph, frontier, result)
        result.expanded_nodes += len(frontier)
        levels[side] += 1

        next_frontier: list[str] = []
        candidates: list[str] = []
        for node_id in frontier:
            for neighbor in neighbors.get(node_id, []):
                if neighbor in parents[side]:
                    continue
                parents[side][neighbor] = node_id
                depth[side][neighbor] = levels[side]
                next_frontier.append(neighbor)
                if neighbor in parents[other]:
                    candidates.append(neighbor)
        frontiers[side] = next_frontier

        if candidates:
            # Every candidate is at the same depth on this side, but not
            # necessarily on the other; the whole level was expanded, so the
            # minimum over this level is a shortest path.
            meeting = min(candidates, key=lambda n: (depth[0][n] + depth[1][n], n))
            break

    result.visited_nodes = len(parents[0].keys() | parents[1].keys())
    if meeting is None:
        # A frontier ran dry (status left at not_connected), or a limit broke
        # the loop and set its own status.
        return result

    forward: list[str] = []
    node: str | None = meeting
    while node is not None:
        forward.append(node)
        node = parents[0][node]
    forward.reverse()
    node = parents[1][meeting]
    while node is not None:
        forward.append(node)
        node = parents[1][node]

    result.path = forward
    result.status = "found"
    await _fill_records(graph, result)
    return result


async def _fill_records(graph: BaseGraphStorage, result: EntityPathResult) -> None:
    """Attach stored node and edge records, in path order.

    Node and edge records use the same shape ``GET /graphs`` returns, so a
    client can merge a path into a subgraph it already shows.
    """
    path = result.path
    node_rows = await graph.get_nodes_batch(path)
    for node_id in path:
        props = dict(node_rows.get(node_id) or {})
        result.nodes.append(
            KnowledgeGraphNode(id=node_id, labels=[node_id], properties=props)
        )

    pairs = [{"src": a, "tgt": b} for a, b in zip(path, path[1:])]
    if not pairs:
        return
    edge_rows = await graph.get_edges_batch(pairs)
    missing = [p for p in pairs if (p["src"], p["tgt"]) not in edge_rows]
    if missing:
        reversed_rows = await graph.get_edges_batch(
            [{"src": p["tgt"], "tgt": p["src"]} for p in missing]
        )
        for (src, tgt), props in reversed_rows.items():
            edge_rows[(tgt, src)] = props
    for a, b in zip(path, path[1:]):
        lo, hi = (a, b) if a <= b else (b, a)
        result.edges.append(
            KnowledgeGraphEdge(
                id=f"{lo}-{hi}",
                type="DIRECTED",
                source=a,
                target=b,
                properties=dict(edge_rows.get((a, b)) or {}),
            )
        )
