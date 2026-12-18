from unittest.mock import AsyncMock

import pytest

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_server_bedrock_rerank(prepare_startup, monkeypatch):
    from lightrag.llm import bedrock

    model = "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
    rank = AsyncMock(return_value=[{"index": 1, "relevance_score": 0.83}])
    monkeypatch.setattr(bedrock, "bedrock_rerank", rank)
    startup = prepare_startup(
        {
            "RERANK_BINDING": "bedrock",
            "RERANK_MODEL": model,
            "RERANK_BINDING_HOST": "https://agent.example.org",
            "AWS_ACCESS_KEY_ID": "access",
            "AWS_SECRET_ACCESS_KEY": "secret",
            "AWS_SESSION_TOKEN": "session",
        }
    )
    func = startup.constructor_kwargs()["rerank_model_func"]
    assert await func(query="q", documents=["x", "y"], top_n=1) == rank.return_value
    rank.assert_awaited_once_with(
        query="q",
        documents=["x", "y"],
        top_n=1,
        model=model,
        endpoint_url="https://agent.example.org",
        aws_access_key_id="access",
        aws_secret_access_key="secret",
        aws_session_token="session",
    )


@pytest.mark.parametrize("model", [None, "amazon.rerank-v1:0"])
def test_server_requires_model_arn(prepare_startup, model):
    startup = prepare_startup({"RERANK_BINDING": "bedrock", "RERANK_MODEL": model})
    with pytest.raises(ValueError, match="RERANK_MODEL"):
        startup.server.create_app(startup.args)
