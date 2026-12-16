# Entity path search

`lightrag/graph_path.py` answers "how is entity A connected to entity B?" It
finds one shortest path, counted in relations (hops), between two stored
entities. `LightRAG.aget_entity_path`, `GET /graph/path`, the
`lightrag graph path` CLI command and the `lightrag_graph_path` MCP tool all
call it.

## Algorithm

The search is a level-synchronous **bidirectional** breadth-first search:

1. Keep a visited map (node to parent) and a frontier for each side. The
   source side starts at `source` and the target side starts at `target`.
2. At each step, expand the **smaller** frontier by one full level. On a
   tie, expand the side that has expanded fewer levels, then the source side.
   That way an isolated endpoint is found to be isolated before the depth
   limit is spent on the other side. All neighbours of a frontier are read in calls to
   `BaseGraphStorage.get_nodes_edges_batch`, at most 500 ids per call.
3. A neighbour that the other side has already visited is a meeting
   candidate. After the whole level is expanded, the candidate with the
   lowest total depth (ties broken by id) is the meeting node. The path is
   the source-side parent chain to that node, followed by the target-side
   parent chain.

Why the first meeting level gives a shortest path: before the level, the two
visited sets were disjoint, so the distance was greater than the sum of the
two depths. Every candidate has a total depth equal to the new sum, so every
candidate is on a shortest path. The search takes the minimum only so that
the result is deterministic.

Neighbours are sorted before they are visited, so a given graph always gives
the same path when several shortest paths exist. Relations are undirected.
`get_node_edges` does not promise that the queried node comes first in each
tuple, so the far endpoint is whichever side is not the queried node.
Self-loops are skipped.

## Limits and status

| Limit | Effect when reached | `status` |
|---|---|---|
| A frontier is empty | That side's whole component was searched. | `not_connected` |
| Sum of both depths reaches `max_depth` | No path of `max_depth` hops or fewer exists. | `depth_limit` |
| Discovered nodes reach `max_visited` | The search stopped early. | `budget_exhausted` |

Only `not_connected` is a definite "no". The budget is checked between
levels, so one level that expands a hub can go past `max_visited` by that
hub's degree. The batch size limits the size of each backend call, not the
total work.

## Measured cost

The benchmark compares the shipped search with a one-sided BFS that stops as
soon as it discovers the target. That is the cheapest one-sided variant. Each
run uses 200 random pairs on a Barabási-Albert graph, a common model for the
hub-heavy degree distribution of extracted knowledge graphs. Both searches
returned the same hop count for every pair.

| Graph | Nodes expanded, median (one-sided / bidirectional) | p95 | Wall time, median |
|---|---|---|---|
| 20,000 nodes, 39,996 edges | 5,290 / 33 (160x) | 16,412 / 111 | 0.96 ms / 0.15 ms |
| 100,000 nodes, 299,991 edges | 18,572 / 58 (320x) | 82,728 / 165 | 6.50 ms / 0.36 ms |

Wall time is in-process with an in-memory graph, from one run. On a
database backend, each expanded node is a row that the database must read
and send. Fewer expanded nodes is the main saving, more than the in-process
time.

## Not done here

- **Backend-native shortest path** (Cypher `shortestPath`, Apache AGE,
  PostgreSQL recursive CTEs). The batch read works on every backend today,
  and its cost is already small. A backend can override this later without
  an API change.
- **Weighted paths.** Relation `weight` is an evidence count, not a
  distance (see the relation weight contract in `docs/ProgramingWithCore.md`).
  Turning it into a cost needs a product decision first.
- **All shortest paths or k paths.** On hub-heavy graphs, the number of
  shortest paths grows very fast. One path plus `GET /graphs` around its
  nodes covers the inspection use case.
