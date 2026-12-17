"""The graph edit journal records manual edits and reverts them safely.

Runs the REST routes against a real ``LightRAG`` (NetworkX graph, JSON KV,
nano vector DB) so the journal sees the same stores, name resolution and
admin write gate production uses. Contract: docs/GraphEditJournal.md.
"""

import json
import os
import sys
from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.graph_edit_journal import JOURNAL_FILE_NAME
from lightrag.utils import (
    EmbeddingFunc,
    Tokenizer,
    compute_mdhash_id,
    make_relation_vdb_ids,
)

pytestmark = pytest.mark.offline

_API_KEY = "fixture-key"
_HEADERS = {"X-API-Key": _API_KEY}


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


async def _no_llm(*args, **kwargs):
    raise AssertionError("Manual graph edits must not call an LLM")


def _make_rag(tmp_path, journal: bool) -> LightRAG:
    return LightRAG(
        working_dir=str(tmp_path),
        workspace=f"journal_{uuid4().hex}",
        llm_model_func=_no_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        graph_edit_journal=journal,
    )


@pytest.fixture
async def rag(tmp_path):
    instance = _make_rag(tmp_path, journal=True)
    await instance.initialize_storages()
    try:
        yield instance
    finally:
        await instance.finalize_storages()


async def _client_for(rag):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from lightrag.api.routers.graph_routes import create_graph_routes

    app = FastAPI()
    app.include_router(create_graph_routes(rag, api_key=_API_KEY))
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture
async def client(rag, monkeypatch):
    # Router imports parse argv; do not hand them pytest's options.
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    async with await _client_for(rag) as http:
        yield http


async def _post(client, path, payload):
    response = await client.post(path, json=payload, headers=_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


async def _create_entity(client, name, description):
    await _post(
        client,
        "/graph/entity/create",
        {
            "entity_name": name,
            "entity_data": {"description": description, "entity_type": "ORG"},
        },
    )


async def _create_relation(client, src, tgt, description, weight=2.5):
    await _post(
        client,
        "/graph/relation/create",
        {
            "source_entity": src,
            "target_entity": tgt,
            "relation_data": {
                "description": description,
                "keywords": "kw",
                "weight": weight,
            },
        },
    )


async def _edits(client, **params):
    response = await client.get("/graph/edits", params=params, headers=_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


async def _latest_id(client, operation):
    body = await _edits(client, operation=operation, limit=1)
    return body["edits"][0]["id"]


async def _revert(client, edit_id):
    return await client.post(f"/graph/edits/{edit_id}/revert", headers=_HEADERS)


@pytest.mark.asyncio
async def test_entity_edit_is_journaled_and_reverted_once(rag, client):
    graph = rag.chunk_entity_relation_graph
    await _create_entity(client, "Acme", "original description")
    await _post(
        client,
        "/graph/entity/edit",
        {
            "entity_name": "Acme",
            "updated_data": {"description": "edited", "entity_type": "COMPANY"},
        },
    )

    entry = (await _edits(client, operation="edit_entity"))["edits"][0]
    assert entry["target"] == {"entity": "Acme"}
    assert entry["before"]["description"] == "original description"
    assert entry["before"]["entity_type"] == "ORG"
    assert entry["after"]["description"] == "edited"
    assert entry["revertible"] is True and entry["reverted_by"] is None

    response = await _revert(client, entry["id"])
    assert response.status_code == 200, response.text
    revert_entry = response.json()["data"]
    assert revert_entry["operation"] == "revert"
    assert revert_entry["reverts"] == entry["id"]

    node = await graph.get_node("Acme")
    assert node["description"] == "original description"
    assert node["entity_type"] == "ORG"

    reverted = await client.get(f"/graph/edits/{entry['id']}", headers=_HEADERS)
    assert reverted.json()["reverted_by"] == revert_entry["id"]
    again = await _revert(client, entry["id"])
    assert again.status_code == 400
    assert "already reverted" in again.json()["detail"]


@pytest.mark.asyncio
async def test_revert_refuses_to_overwrite_a_later_edit(rag, client):
    graph = rag.chunk_entity_relation_graph
    await _create_entity(client, "Acme", "v1")
    for description in ("v2", "v3"):
        await _post(
            client,
            "/graph/entity/edit",
            {"entity_name": "Acme", "updated_data": {"description": description}},
        )
    older, newer = [
        e["id"] for e in (await _edits(client, operation="edit_entity"))["edits"]
    ][::-1]

    conflict = await _revert(client, older)
    assert conflict.status_code == 409, conflict.text
    assert (await graph.get_node("Acme"))["description"] == "v3"

    assert (await _revert(client, newer)).status_code == 200
    assert (await _revert(client, older)).status_code == 200
    assert (await graph.get_node("Acme"))["description"] == "v1"


@pytest.mark.asyncio
async def test_entity_deletion_revert_restores_entity_and_relations(rag, client):
    graph = rag.chunk_entity_relation_graph
    for name in ("Acme", "Globex", "Initech"):
        await _create_entity(client, name, f"{name} description")
    await _create_relation(client, "Acme", "Globex", "supplies", weight=3.5)
    await _create_relation(client, "Initech", "Acme", "competes", weight=1.25)
    before_edges = {
        frozenset(pair): await graph.get_edge(*pair)
        for pair in (("Acme", "Globex"), ("Initech", "Acme"))
    }

    response = await client.request(
        "DELETE",
        "/graph/entity/delete",
        json={"entity_name": "Acme"},
        headers=_HEADERS,
    )
    assert response.status_code == 200, response.text
    assert not await graph.has_node("Acme")

    entry = (await _edits(client, operation="delete_entity"))["edits"][0]
    assert len(entry["before"]["relations"]) == 2

    response = await _revert(client, entry["id"])
    assert response.status_code == 200, response.text
    node = await graph.get_node("Acme")
    assert node["description"] == "Acme description"
    for pair, edge in before_edges.items():
        restored = await graph.get_edge(*pair)
        assert restored["description"] == edge["description"]
        assert float(restored["weight"]) == float(edge["weight"])
    # The vector stores are restored too, not only the graph.
    assert await rag.entities_vdb.get_by_id(compute_mdhash_id("Acme", prefix="ent-"))
    for pair in before_edges:
        ids = make_relation_vdb_ids(*sorted(pair))
        assert [row for row in await rag.relationships_vdb.get_by_ids(ids) if row], pair


@pytest.mark.asyncio
async def test_relation_edit_and_deletion_revert(rag, client):
    graph = rag.chunk_entity_relation_graph
    for name in ("Acme", "Globex"):
        await _create_entity(client, name, f"{name} description")
    await _create_relation(client, "Acme", "Globex", "supplies", weight=2.5)
    await _post(
        client,
        "/graph/relation/edit",
        {
            "source_id": "Acme",
            "target_id": "Globex",
            "updated_data": {"description": "buys from", "weight": 7.0},
        },
    )
    edit_id = await _latest_id(client, "edit_relation")
    assert (await _revert(client, edit_id)).status_code == 200
    edge = await graph.get_edge("Acme", "Globex")
    assert edge["description"] == "supplies"
    assert float(edge["weight"]) == 2.5

    response = await client.request(
        "DELETE",
        "/graph/relation/delete",
        json={"source_entity": "Acme", "target_entity": "Globex"},
        headers=_HEADERS,
    )
    assert response.status_code == 200, response.text
    assert await graph.get_edge("Acme", "Globex") is None
    delete_id = await _latest_id(client, "delete_relation")
    assert (await _revert(client, delete_id)).status_code == 200
    restored = await graph.get_edge("Acme", "Globex")
    assert restored["description"] == "supplies"
    assert float(restored["weight"]) == 2.5


@pytest.mark.asyncio
async def test_creation_reverts_in_reverse_order(rag, client):
    graph = rag.chunk_entity_relation_graph
    await _create_entity(client, "Acme", "a")
    await _create_entity(client, "Globex", "g")
    await _create_relation(client, "Acme", "Globex", "supplies")
    entity_id = (await _edits(client, operation="create_entity", limit=1))["edits"][0][
        "id"
    ]

    blocked = await _revert(client, entity_id)
    assert blocked.status_code == 409
    assert "relations" in blocked.json()["detail"]
    assert await graph.has_node("Globex")

    relation_id = await _latest_id(client, "create_relation")
    assert (await _revert(client, relation_id)).status_code == 200
    assert await graph.get_edge("Acme", "Globex") is None
    assert (await _revert(client, entity_id)).status_code == 200
    assert not await graph.has_node("Globex")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["merge_entities", "rename"])
async def test_merge_and_rename_are_journaled_but_not_revertible(
    rag, client, operation
):
    graph = rag.chunk_entity_relation_graph
    await _create_entity(client, "Acme", "a")
    await _create_entity(client, "Acme Corp", "b")
    if operation == "merge_entities":
        await _post(
            client,
            "/graph/entities/merge",
            {"entities_to_change": ["Acme Corp"], "entity_to_change_into": "Acme"},
        )
        kind = "merge_entities"
    else:
        await _post(
            client,
            "/graph/entity/edit",
            {
                "entity_name": "Acme Corp",
                "updated_data": {"entity_name": "Globex"},
                "allow_rename": True,
            },
        )
        kind = "edit_entity"
    entry = (await _edits(client, operation=kind, limit=1))["edits"][0]
    assert entry["revertible"] is False
    assert entry["not_revertible_reason"]
    nodes_before = sorted(await graph.get_all_labels())

    response = await _revert(client, entry["id"])
    assert response.status_code == 400
    assert sorted(await graph.get_all_labels()) == nodes_before


@pytest.mark.asyncio
async def test_journal_off_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    rag = _make_rag(tmp_path, journal=False)
    await rag.initialize_storages()
    try:
        async with await _client_for(rag) as client:
            await _create_entity(client, "Acme", "a")
            assert await _edits(client) == {"enabled": False, "edits": []}
            assert (await _revert(client, "missing")).status_code == 404
        journal_path = os.path.join(str(tmp_path), rag.workspace, JOURNAL_FILE_NAME)
        assert not os.path.exists(journal_path)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_torn_journal_line_is_skipped(rag, client):
    await _create_entity(client, "Acme", "a")
    path = os.path.join(rag.working_dir, rag.workspace, JOURNAL_FILE_NAME)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"id": "torn", "operat')
    await _create_entity(client, "Globex", "g")

    with open(path, encoding="utf-8") as handle:
        assert sum(1 for line in handle if line.strip()) == 3
    edits = (await _edits(client))["edits"]
    assert [e["target"]["entity"] for e in edits] == ["Globex", "Acme"]
    assert all(json.dumps(e) for e in edits)
