"""QueryParam.entity_types end to end: a custom KG on the file-backed default
storages, queried through ``aquery_data`` and ``aquery_llm`` with a stub LLM.

Every embedding is the same vector, so every entity and relation clears the
cosine threshold equally and the vector search order says nothing about type:
only the filter can explain which types come back.

New file because no existing test could take these cases.
test_query_doc_filter.py drives its filter through mocked storages, and the
filter here is a graph property, so mocks would only restate the
implementation. The other tests in tests/operate stop at context building,
not at retrieval from a real graph, and none of them reads the answer cache
key.
"""

from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.query_validation import QueryEntityTypeError
from lightrag.utils import EmbeddingFunc, Tokenizer

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

# Bob's type is written as the graph-editing API would keep it, not as
# extraction stores it; the filter must still match it.
_TYPES = {
    "Alice": "person",
    "Bob": "Person",
    "Acme": "organization",
    "Paris": "location",
    "Berlin": "location",
}
_RELATIONS = [
    ("Alice", "Acme", "Alice works at Acme."),
    ("Bob", "Alice", "Bob mentors Alice."),
    ("Acme", "Paris", "Acme is headquartered in Paris."),
    ("Paris", "Berlin", "Paris and Berlin are twin cities."),
]
_LOCATIONS = {"Paris", "Berlin"}
_PEOPLE = {"Alice", "Bob"}


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


@pytest.fixture
async def rag(tmp_path):
    answers = []

    async def llm(prompt, system_prompt=None, history_messages=None, **kwargs):
        answers.append(prompt)
        return f"answer {len(answers)}"

    instance = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"entity_type_filter_{uuid4().hex}",
        llm_model_func=llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
    )
    await instance.initialize_storages()
    await instance.ainsert_custom_kg(
        {
            "chunks": [
                {
                    "content": "Notes about people, companies and cities.",
                    "source_id": "notes",
                    "file_path": "notes.md",
                }
            ],
            "entities": [
                {
                    "entity_name": name,
                    "entity_type": entity_type,
                    "description": f"{name} is a {entity_type}.",
                    "source_id": "notes",
                    "file_path": "notes.md",
                }
                for name, entity_type in _TYPES.items()
            ],
            "relationships": [
                {
                    "src_id": src,
                    "tgt_id": tgt,
                    "description": description,
                    "keywords": "related",
                    "weight": 1.0,
                    "source_id": "notes",
                    "file_path": "notes.md",
                }
                for src, tgt, description in _RELATIONS
            ],
        }
    )
    instance.answers = answers
    try:
        yield instance
    finally:
        await instance.finalize_storages()


def _param(mode, **kwargs):
    # Explicit keywords: no keyword-extraction call, so every LLM call the
    # stub records is an answer.
    return QueryParam(
        mode=mode,
        hl_keywords=["relationships between things"],
        ll_keywords=["named things"],
        enable_rerank=False,
        **kwargs,
    )


def _names(result):
    return {e["entity_name"] for e in result["data"]["entities"]}


def _pairs(result):
    return {
        frozenset((r["src_id"], r["tgt_id"])) for r in result["data"]["relationships"]
    }


async def test_unfiltered_query_sees_every_type(rag):
    result = await rag.aquery_data("Who is related to whom?", _param("hybrid"))

    assert _names(result) == set(_TYPES)
    assert len(_pairs(result)) == len(_RELATIONS)


async def test_local_keeps_only_listed_types_and_their_relations(rag):
    result = await rag.aquery_data(
        "Who is related to whom?",
        _param("local", top_k=2, entity_types=["PERSON"]),
    )

    # Both people, Bob's "Person" included, and nothing else.
    assert _names(result) == _PEOPLE
    assert result["data"]["relationships"]
    assert all(pair & _PEOPLE for pair in _pairs(result))


async def test_local_over_fetches_so_top_k_is_still_met(rag):
    # Without over-fetching, a top_k=1 search reads one entity of any type
    # and a non-location leaves nothing. Four candidates of five always hold
    # one of the two locations.
    result = await rag.aquery_data(
        "Which cities?", _param("local", top_k=1, entity_types=["location"])
    )

    assert len(result["data"]["entities"]) == 1
    assert _names(result) <= _LOCATIONS


async def test_global_keeps_relations_touching_a_listed_type(rag):
    result = await rag.aquery_data(
        "Which cities?", _param("global", entity_types=["Location"])
    )

    assert _pairs(result) == {
        frozenset(("Acme", "Paris")),
        frozenset(("Paris", "Berlin")),
    }
    # Acme is an endpoint of a kept relation but not a listed type.
    assert _names(result) == _LOCATIONS


@pytest.mark.parametrize("mode", ["hybrid", "mix"])
async def test_every_graph_mode_filters_entities(rag, mode):
    result = await rag.aquery_data(
        "Which companies?", _param(mode, entity_types=["organization"])
    )

    assert _names(result) == {"Acme"}
    assert result["data"]["relationships"]
    assert all("Acme" in pair for pair in _pairs(result))


async def test_a_type_nobody_has_returns_no_graph_evidence(rag):
    result = await rag.aquery_data(
        "Which events?", _param("hybrid", entity_types=["event"])
    )

    assert result["data"].get("entities", []) == []
    assert result["data"].get("relationships", []) == []


@pytest.mark.parametrize("mode", ["naive", "bypass"])
async def test_modes_without_a_graph_refuse_the_filter(rag, mode):
    with pytest.raises(QueryEntityTypeError, match=mode):
        await rag.aquery_data("Who is related?", _param(mode, entity_types=["person"]))
    with pytest.raises(QueryEntityTypeError, match=mode):
        await rag.aquery_llm("Who is related?", _param(mode, entity_types=["person"]))
    assert rag.answers == []


async def test_the_filter_is_part_of_the_answer_cache_key(rag):
    question = "Who is related to whom?"

    unfiltered = await rag.aquery_llm(question, _param("local"))
    filtered = await rag.aquery_llm(question, _param("local", entity_types=["person"]))
    # Same types in another spelling and order: the same filter.
    again = await rag.aquery_llm(question, _param("local", entity_types=[" Person"]))

    assert unfiltered["llm_response"]["content"] == "answer 1"
    assert filtered["llm_response"]["content"] == "answer 2"
    assert again["llm_response"]["content"] == "answer 2"
    assert len(rag.answers) == 2


async def test_the_callers_query_param_is_not_changed(rag):
    param = _param("local", entity_types=["Person", "person"])

    await rag.aquery_data("Who is related to whom?", param)
    await rag.aquery_llm("Who is related to whom?", param)

    assert param.entity_types == ["Person", "person"]


async def test_without_over_fetch_the_filter_can_starve_top_k(rag, monkeypatch):
    # The control for test_local_over_fetches_so_top_k_is_still_met. With no
    # over-fetch a top_k=1 search reads one candidate, the same one for both
    # filters. It has one type, so at least one of the two filters finds
    # nothing, whatever order the equal vectors come back in.
    monkeypatch.setattr("lightrag.operate.ENTITY_TYPE_FILTER_OVERSAMPLE", 1)

    counts = []
    for entity_type in ("location", "person"):
        result = await rag.aquery_data(
            "Which ones?", _param("local", top_k=1, entity_types=[entity_type])
        )
        counts.append(len(result["data"].get("entities", [])))

    assert 0 in counts
