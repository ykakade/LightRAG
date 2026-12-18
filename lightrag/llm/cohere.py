"""Cohere embedding binding (the Cohere v2 ``/embed`` REST API).

Calls Cohere directly over HTTP with aiohttp, so it needs no ``cohere`` SDK
package. Cohere models reached through Amazon Bedrock use
``lightrag.llm.bedrock.bedrock_embed`` instead.
"""

from __future__ import annotations

import os
import re

import aiohttp
import numpy as np
from tenacity import retry, retry_if_exception, wait_exponential

from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm._aiohttp_retry import (
    aiohttp_retry_after,
    is_aiohttp_rate_limit_error,
    is_transient_aiohttp_error,
)
from lightrag.llm._rate_limit_retry import (
    RateLimitAwareRetry,
    embedding_rate_limit_budget,
)
from lightrag.utils import embedding_timeout, logger, wrap_embedding_func_with_attrs

DEFAULT_COHERE_BASE_URL = "https://api.cohere.com"

# The v2 /embed endpoint accepts at most this many texts in one request.
COHERE_MAX_TEXTS_PER_REQUEST = 96

# Input types Cohere's v2 /embed endpoint accepts for text.
COHERE_INPUT_TYPES = frozenset(
    {"search_document", "search_query", "classification", "clustering"}
)


def cohere_embed_url(base_url: str | None) -> str:
    """Resolve the ``/v2/embed`` URL from a host, a ``/v2`` base or a full URL.

    ``None`` or a blank value means Cohere's public API. A trailing slash is
    ignored, so ``https://api.cohere.com/``, ``https://api.cohere.com/v2`` and
    ``https://api.cohere.com/v2/embed`` all resolve to the same endpoint.
    """
    base = (base_url or "").strip().rstrip("/") or DEFAULT_COHERE_BASE_URL
    if base.endswith("/embed"):
        return base
    if base.endswith("/v2"):
        return f"{base}/embed"
    return f"{base}/v2/embed"


# Embed v2 / v3 models (embed-english-v3.0, embed-multilingual-light-v3.0, ...).
_FIXED_DIMENSION_MODEL = re.compile(r"embed-[a-z-]*v[23]\.0")


def supports_output_dimension(model: str) -> bool:
    """Whether ``model`` accepts ``output_dimension`` (Embed v4 and later).

    Embed v2 / v3 models have a fixed dimension and reject the field. Any
    other name, including a gateway alias, is sent the field.
    """
    return _FIXED_DIMENSION_MODEL.fullmatch(model) is None


def _resolve_input_type(input_type: str | None, context: str | None) -> str:
    if input_type is None:
        return "search_query" if context == "query" else "search_document"
    if input_type not in COHERE_INPUT_TYPES:
        raise ValueError(
            f"Unsupported Cohere input_type {input_type!r}; expected one of "
            f"{sorted(COHERE_INPUT_TYPES)}"
        )
    return input_type


def _response_error(response: aiohttp.ClientResponse, body: str) -> Exception:
    # Cohere answers errors with {"message": "..."}; a gateway may send HTML.
    message = body.strip()
    if "text/html" in response.headers.get("content-type", "").lower():
        message = f"HTTP {response.status} from the Cohere endpoint (HTML error page)"
    return aiohttp.ClientResponseError(
        request_info=response.request_info,
        history=response.history,
        status=response.status,
        message=f"Cohere API error: {message[:500]}",
        # Retry-After, read by the 429 schedule below.
        headers=response.headers,
    )


# A throughput 429 is waited out within the call's embedding timeout (the
# shared schedule in lightrag.llm._rate_limit_retry); every other transient
# error gets three attempts. Applied per request, so a failure in one batch
# never re-sends the batches that already succeeded.
_EMBED_RETRY = RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=60),
    embedding_rate_limit_budget,
    is_rate_limit=is_aiohttp_rate_limit_error,
    retry_after=aiohttp_retry_after,
)


@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    retry=retry_if_exception(is_transient_aiohttp_error),
    reraise=True,
)
async def _post_embed(
    url: str, headers: dict[str, str], payload: dict, timeout: float | None
) -> list[list[float]]:
    """POST one ``/v2/embed`` request and return its float vectors."""
    session_kwargs = {}
    if timeout is not None:
        session_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(url, headers=headers, json=payload) as response:
            if response.status != 200:
                body = await response.text(errors="replace")
                error = _response_error(response, body)
                logger.error(str(error))
                raise error
            data = await response.json()

    billed = (data.get("meta") or {}).get("billed_units") or {}
    if isinstance(billed, dict):
        # For the embedding token counter check; a no-op unless one is running.
        report_embedding_usage(billed.get("input_tokens"))

    vectors = (data.get("embeddings") or {}).get("float")
    texts = payload["texts"]
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        got = len(vectors) if isinstance(vectors, list) else "no"
        raise ValueError(
            f"Cohere API returned {got} float embeddings for {len(texts)} texts"
        )
    return vectors


@wrap_embedding_func_with_attrs(
    embedding_dim=1536,
    max_token_size=8192,
    model_name="embed-v4.0",
    supports_asymmetric=True,
)
async def cohere_embed(
    texts: list[str],
    model: str = "embed-v4.0",
    embedding_dim: int | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    input_type: str | None = None,
    context: str | None = None,
    truncate: str = "NONE",
    timeout: float | None = None,
) -> np.ndarray:
    """Embed ``texts`` with Cohere's v2 ``/embed`` API.

    Args:
        texts: Texts to embed. Requests are split into batches of at most
            96 texts (Cohere's per-request limit) and sent in order.
        model: Cohere model name, e.g. ``embed-v4.0`` (default, 1536 dims),
            ``embed-english-v3.0`` / ``embed-multilingual-v3.0`` (1024 dims)
            or their ``-light-`` variants (384 dims). A model other than the
            default needs a matching ``EMBEDDING_DIM``.
        embedding_dim: Output dimension, sent as ``output_dimension`` to
            Embed v4 models (256, 512, 1024 or 1536). Never sent to a v3
            model, whose dimension is fixed. ``None`` keeps the model default.
        base_url: Cohere host, ``/v2`` base, or full ``/v2/embed`` URL, for a
            gateway or a private deployment. ``None`` uses
            ``https://api.cohere.com``.
        api_key: Cohere API key. Falls back to ``COHERE_API_KEY``, then to
            ``CO_API_KEY`` (the name Cohere's SDK reads).
        input_type: Explicit Cohere ``input_type``; overrides ``context``.
        context: LightRAG embedding context, injected when asymmetric mode is
            on: ``"query"`` sends ``search_query``; anything else (including
            no context) sends ``search_document``.
        truncate: Cohere ``truncate`` mode. ``"NONE"`` (default) makes Cohere
            reject an over-long text instead of silently embedding a prefix
            of it; ``"END"`` or ``"START"`` truncate on Cohere's side.
        timeout: Total timeout in seconds for one request attempt. ``None``
            uses LightRAG's ``default_embedding_timeout`` inside a LightRAG
            embedding call; 0 or a negative value, or ``None`` outside one,
            keeps aiohttp's session default.

    Returns:
        A ``float32`` array with one row per input text, in input order.

    Raises:
        ValueError: No API key, an unknown ``input_type``, or a response
            whose vector count does not match the request.
        aiohttp.ClientResponseError: Cohere answered with an error status.
            Connection failures and 408 / 409 / 5xx are retried up to three
            attempts per request; a 429 is retried within the embedding
            timeout, honoring ``Retry-After``. A bad key or malformed request
            (other 4xx) fails at once.
    """
    effective_api_key = (
        api_key or os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY")
    )
    if not effective_api_key:
        raise ValueError(
            "A Cohere API key is required: set EMBEDDING_BINDING_API_KEY, "
            "COHERE_API_KEY or CO_API_KEY"
        )
    if not texts:
        return np.empty((0, embedding_dim or 0), dtype=np.float32)

    url = cohere_embed_url(base_url)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {effective_api_key}",
    }
    base_payload: dict = {
        "model": model,
        "input_type": _resolve_input_type(input_type, context),
        "embedding_types": ["float"],
        "truncate": truncate,
    }
    if embedding_dim and supports_output_dimension(model):
        base_payload["output_dimension"] = embedding_dim

    request_timeout = embedding_timeout(timeout)
    rows: list[list[float]] = []
    for start in range(0, len(texts), COHERE_MAX_TEXTS_PER_REQUEST):
        batch = list(texts[start : start + COHERE_MAX_TEXTS_PER_REQUEST])
        rows.extend(
            await _post_embed(
                url, headers, {**base_payload, "texts": batch}, request_timeout
            )
        )

    embeddings = np.asarray(rows, dtype=np.float32)
    logger.debug(f"Cohere embeddings generated: shape {embeddings.shape}")
    return embeddings
