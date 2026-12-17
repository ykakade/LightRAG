"""The retrieval checker scores saved results. These cases need source offsets."""

import json

import pytest

from lightrag.evaluation import chunk_evidence as evaluator
from tests.chunker.test_chunking import make_tokenizer

pytestmark = pytest.mark.offline

FIXED = {
    "strategy": "fixed_token",
    "chunk_token_size": 64,
    "chunk_overlap_token_size": 0,
}


def test_paired_losses_even_at_equal_coverage(tmp_path, monkeypatch, capsys):
    """test_batch_diagnostics consumes query responses and cannot exercise chunking."""
    text = "界" * 50 + "|" + "界" * 64
    data = {
        "baseline": "plain",
        "profiles": {
            "sections": {**FIXED, "split_by_character": "|"},
            "plain": FIXED,
            "overlap": {**FIXED, "chunk_overlap_token_size": 12},
        },
        "documents": {
            "manual": {
                "text": text,
                "evidence": {
                    "second": {"start": 60, "quote": "界" * 10},
                    "separator": {"start": 49, "quote": "界|界"},
                    "first": {"start": 0, "quote": "界" * 10},
                },
            },
            "copy": {
                "text": "界" * 10,
                "evidence": {"second": {"start": 0, "quote": "界" * 10}},
            },
        },
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(evaluator, "TiktokenTokenizer", lambda model: make_tokenizer())
    assert evaluator.main([str(path), "--fail-on-loss"]) == 1
    output = capsys.readouterr().out
    assert "界" not in output
    profiles = json.loads(output)["profiles"]
    plain, sections, overlap = (profiles[k] for k in ("plain", "sections", "overlap"))
    assert plain["coverage"] == sections["coverage"] == 0.75
    assert plain["documents"]["manual"]["evidence"]["second"]["prefix_chars"] == 4
    assert sections["gained"] == [["manual", "second"]]
    assert sections["lost"] == [["manual", "separator"]]
    assert overlap["intact"] == 4
    assert overlap["repeated_chars"] == 12
    assert overlap["tokens"] == len(text) + 12 + 10
    assert overlap["documents"]["manual"]["evidence"]["second"]["chunk_span"] == [
        52,
        115,
    ]


def test_recursive_after_embedding_split():
    """test_batch_diagnostics has no embedding guard or projected child spans."""
    pytest.importorskip("langchain_text_splitters")
    experiment = evaluator.Experiment(
        baseline="r",
        profiles={
            "r": {**FIXED, "strategy": "recursive_character", "separators": ["|"]}
        },
        documents={
            "d": {
                "text": "a" * 120,
                "evidence": {
                    "cut": {"start": 61, "quote": "aaaa"},
                    "end": {"start": 116, "quote": "aaaa"},
                },
            }
        },
    )
    tokenizer = make_tokenizer()
    assert evaluator.compare(experiment, tokenizer)["profiles"]["r"]["intact"] == 2
    experiment.embedding_window = evaluator.Window(
        chunk_token_size=64, chunk_overlap_token_size=0
    )
    result = evaluator.compare(experiment, tokenizer)["profiles"]["r"]
    assert result["intact"] == 1
    evidence = result["documents"]["d"]["evidence"]
    assert evidence["cut"]["chunk_index"] is None
    assert evidence["end"]["chunk_span"] == [64, 120]


def test_invalid_experiment(tmp_path, capsys):
    """test_main_rejects_invalid_inputs validates a different CLI and schema."""
    path = tmp_path / "invalid.json"
    path.write_text(
        json.dumps(
            {
                "baseline": "bad",
                "profiles": {"bad": {**FIXED, "chunk_overlap_token_size": 64}},
                "documents": {
                    "d": {
                        "text": "private",
                        "evidence": {"stale": {"start": 1, "quote": "private"}},
                    }
                },
            }
        )
    )
    with pytest.raises(SystemExit) as error:
        evaluator.main([str(path)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "overlap must be smaller" in captured.err
    assert "stale" in captured.err and "private" not in captured.err
