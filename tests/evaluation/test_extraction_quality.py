"""Gold-set scoring of extracted knowledge graphs.

The scorer reads only a gold JSON file and ``lightrag-export-graph`` jsonl
exports, so these tests write both directly. Nothing here needs the optional
evaluation stack, an LLM or a storage backend.
"""

import json

import pytest

from lightrag.evaluation import extraction_quality as module

pytestmark = pytest.mark.offline

GOLD = {
    "format": "lightrag-extraction-gold",
    "version": 1,
    "entities": [
        {"name": "118e régiment d'infanterie", "type": "organization"},
        {"name": "Sous-lieutenant", "type": "rank"},
        {"name": "Marne", "type": "location", "aliases": ["Battle of the Marne"]},
        {"name": "Joffre"},
    ],
    "relations": [
        {"source": "118e régiment d'infanterie", "target": "Marne"},
        {"source": "Joffre", "target": "Battle of the Marne"},
        {"source": "Sous-lieutenant", "target": "Joffre"},
    ],
}


def write_gold(tmp_path, gold=GOLD, name="gold.json"):
    path = tmp_path / name
    path.write_text(json.dumps(gold, ensure_ascii=False), encoding="utf-8")
    return path


def write_graph(tmp_path, nodes, edges, name="graph.jsonl", header=None):
    """nodes: (id, type, file_path); edges: (source, target, file_path)."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        header
        or {
            "type": "header",
            "format": "lightrag-graph",
            "version": 1,
            "graph_storage": "NetworkXStorage",
            "workspace": "",
        }
    ]
    for node_id, entity_type, file_path in nodes:
        lines.append(
            {
                "type": "node",
                "id": node_id,
                "properties": {
                    "entity_id": node_id,
                    "entity_type": entity_type,
                    "description": "d",
                    "file_path": file_path,
                },
            }
        )
    for source, target, file_path in edges:
        lines.append(
            {
                "type": "edge",
                "source": source,
                "target": target,
                "properties": {"weight": 1.0, "file_path": file_path},
            }
        )
    path.write_text(
        "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [
        ("Sous‑lieutenant", "sous-lieutenant"),  # non-breaking hyphen
        ("118ᵉ Régiment d’Infanterie", "118e régiment d'infanterie"),
        ("  “Marne”  ", "marne"),
        ("ＲＡＧ\tSystem", "rag system"),  # full-width, tab
    ],
)
def test_normalized_names_fold_extraction_variants(predicted, gold):
    assert module.normalize_name(predicted) == module.normalize_name(gold)
    assert module.normalize_name(predicted, "exact") != module.normalize_name(
        gold, "exact"
    )


def test_score_counts_duplicates_types_relations_and_near_misses(tmp_path):
    gold = module.load_gold(write_gold(tmp_path))
    graph = module.load_graph(
        write_graph(
            tmp_path,
            nodes=[
                ("118e Régiment d’Infanterie", "organization", "a.txt"),
                ("118e régiment d'infanterie", "organization", "a.txt"),
                ("Sous‑lieutenant", "person", "a.txt"),  # wrong type
                ("Battle of the Marne", "LOCATION", "a.txt"),  # via alias
                ("Jofre", "person", "a.txt"),  # typo: near miss of Joffre
                ("Verdun", "location", "a.txt"),
            ],
            edges=[
                # Duplicate nodes of the same gold pair: one match, one dup.
                ("118e Régiment d’Infanterie", "Battle of the Marne", "a.txt"),
                ("Battle of the Marne", "118e régiment d'infanterie", "a.txt"),
                # Both ends known, but not a gold relation.
                ("Sous‑lieutenant", "Battle of the Marne", "a.txt"),
                # Endpoint not a gold entity.
                ("Jofre", "Battle of the Marne", "a.txt"),
            ],
        )
    )

    result = module.score(gold, graph)

    entities = result["entities"]
    assert entities["matched"] == 3
    assert entities["predicted"] == 6
    assert entities["duplicate_nodes"] == 1
    assert entities["precision"] == 0.5
    assert entities["recall"] == 0.75
    assert entities["f1"] == 0.6
    # Joffre has no type in the gold set, so three matched entities are typed
    # and the rank is wrong.
    assert (entities["typed"], entities["type_accuracy"]) == (3, 0.6667)

    relations = result["relations"]
    assert relations["predicted"] == 4
    assert relations["matched"] == 1
    assert relations["duplicate_edges"] == 1
    assert relations["unresolved_endpoint_edges"] == 1
    assert (relations["precision"], relations["recall"]) == (0.25, 0.3333)

    examples = result["examples"]
    assert examples["missed_entities"] == ["Joffre"]
    assert examples["spurious_entities"] == ["Jofre", "Verdun"]
    assert examples["near_misses"] == [
        {"gold": "Joffre", "predicted": "Jofre", "similarity": 0.9091}
    ]
    assert examples["duplicate_groups"] == [
        {
            "gold": "118e régiment d'infanterie",
            "nodes": ["118e Régiment d’Infanterie", "118e régiment d'infanterie"],
        }
    ]
    assert examples["type_mismatches"] == [
        {"entity": "Sous-lieutenant", "expected": "rank", "predicted": "person"}
    ]
    assert examples["missed_relations"] == [
        ["Marne", "Joffre"],
        ["Sous-lieutenant", "Joffre"],
    ]


def test_exact_match_treats_variants_as_spurious(tmp_path):
    gold = module.load_gold(write_gold(tmp_path), match="exact")
    graph = module.load_graph(
        write_graph(tmp_path, [("Sous‑lieutenant", "rank", "a.txt")], [])
    )
    result = module.score(gold, graph)
    assert result["entities"]["matched"] == 0
    assert result["examples"]["spurious_entities"] == ["Sous‑lieutenant"]


def test_file_scope_keeps_only_nodes_and_edges_naming_a_scoped_file(tmp_path):
    path = write_graph(
        tmp_path,
        nodes=[
            ("Marne", "location", "other.txt<SEP>/data/in/history.pdf"),
            ("Joffre", "person", "other.txt"),
            ("Verdun", "location", None),
        ],
        edges=[
            ("Marne", "Joffre", "/data/in/history.pdf"),
            ("Joffre", "Verdun", "other.txt"),
        ],
    )

    graph = module.load_graph(path, files=["history.pdf"])

    assert graph.nodes == {"Marne": "location"}
    assert graph.edges == [("Marne", "Joffre")]
    assert (graph.out_of_scope_nodes, graph.out_of_scope_edges) == (2, 1)


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"format": "other"}, "format must be"),
        ({"version": 2}, "unsupported version"),
        ({"entities": []}, "entities must be a non-empty list"),
        (
            {"entities": [{"name": "Marne"}, {"name": "x", "aliases": ["MARNE"]}]},
            "matches gold entity 'Marne'",
        ),
        (
            {
                "entities": [{"name": "Marne"}],
                "relations": [{"source": "Marne", "target": "Paris"}],
            },
            "'Paris' is not a gold entity",
        ),
        (
            {
                "entities": [{"name": "Marne", "aliases": ["Battle"]}],
                "relations": [{"source": "Marne", "target": "Battle"}],
            },
            "links an entity to itself",
        ),
        (
            {
                "entities": [{"name": "A"}, {"name": "B"}],
                "relations": [
                    {"source": "A", "target": "B"},
                    {"source": "B", "target": "A"},
                ],
            },
            "relations are undirected",
        ),
    ],
)
def test_gold_set_is_rejected_when_ambiguous_or_malformed(tmp_path, patch, message):
    with pytest.raises(module.ExtractionEvalError, match=message):
        module.load_gold(write_gold(tmp_path, {**GOLD, **patch}))


def test_graph_without_export_header_is_rejected(tmp_path):
    path = write_graph(tmp_path, [], [], header={"type": "node", "id": "x"})
    with pytest.raises(module.ExtractionEvalError, match="header"):
        module.load_graph(path)


def test_cli_compares_runs_and_enforces_thresholds(tmp_path, capsys):
    gold_path = write_gold(tmp_path)
    good_nodes = [
        ("118e régiment d'infanterie", "organization", "a.txt"),
        ("Sous-lieutenant", "rank", "a.txt"),
        ("Marne", "location", "a.txt"),
        ("Joffre", "person", "a.txt"),
    ]
    baseline = write_graph(tmp_path, good_nodes[:2], [], name="base/graph.jsonl")
    candidate = write_graph(
        tmp_path,
        good_nodes,
        [("Joffre", "Marne", "a.txt")],
        name="cand/graph.jsonl",
    )
    output = tmp_path / "summary.json"

    code = module.run(
        [
            str(gold_path),
            str(baseline),
            f"new={candidate}",
            "--min",
            "entities.recall=0.9",
            "--output",
            str(output),
        ]
    )

    assert code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary == json.loads(output.read_text(encoding="utf-8"))
    assert list(summary["runs"]) == ["base", "new"]
    assert summary["deltas"]["baseline"] == "base"
    assert summary["deltas"]["runs"]["new"]["entities.recall"] == 0.5
    # The baseline has no edges, so its relation precision is undefined.
    assert summary["deltas"]["runs"]["new"]["relations.precision"] is None
    assert summary["deltas"]["runs"]["new"]["relations.recall"] == 0.3333
    assert summary["passed"] is False
    assert summary["thresholds"]["failures"] == [
        {"run": "base", "metric": "entities.recall", "value": 0.5, "min": 0.9}
    ]
    assert "threshold failed: base entities.recall" in captured.err


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--min", "entities.f2=0.5"],
        ["--min", "entities.f1=1.5"],
        ["--output", "GOLD"],
    ],
)
def test_cli_rejects_bad_arguments_without_writing(tmp_path, capsys, extra_args):
    gold_path = write_gold(tmp_path)
    before = gold_path.read_bytes()
    graph = write_graph(tmp_path, [("Marne", "location", "a.txt")], [])
    args = [str(gold_path) if arg == "GOLD" else arg for arg in extra_args]

    assert module.run([str(gold_path), str(graph), *args]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert gold_path.read_bytes() == before
