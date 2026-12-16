"""OpenAI-compatible chat API: ``GET /v1/models`` and ``POST /v1/chat/completions``.

Lets any OpenAI Chat Completions client (the ``openai`` SDKs, LangChain
``ChatOpenAI``, LlamaIndex ``OpenAILike``, LibreChat, Open WebUI's OpenAI
connection, ...) use LightRAG as a model. The behavior mirrors the
Ollama-compatible ``/api/chat`` route and reuses its helpers:

* the last message must come from the user and becomes the query; the other
  non-system messages become ``conversation_history``;
* the query mode is chosen by a message prefix (``/local``, ``/bypass``,
  ``/[instruction]``, ... see :func:`parse_query_mode`), or, when the message
  has none, by the optional non-standard ``mode`` field that OpenAI SDKs send
  through ``extra_body``;
* ``system`` and ``developer`` messages become the query's ``user_prompt``
  (on ``/bypass``, the LLM's system prompt), so a client's instructions are
  not dropped;
* the input size limits are those of ``/api/chat``: 413 for size, 400 for shape.

Streaming follows docs/design/StreamingTeardown.md: the upstream is consumed
through ``iter_async_stream`` and the response is a ``ManagedStreamingResponse``
whose ``on_close`` closes both the body and the upstream.

Not supported: ``/v1/completions``, ``/v1/embeddings``, tools, ``n > 1``,
logprobs and image content parts (refused with 400). Usage figures are tiktoken
estimates of the client's messages and the answer; they do not count the
retrieved context.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Annotated, Any, List, Literal, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lightrag import LightRAG, QueryParam
from lightrag.api.input_limits import count_conversation_input_chars
from lightrag.api.routers.ollama_api import (
    PayloadTooLargeError,
    SearchMode,
    _bound_input_chars,
    _done_reason,
    _require_nonempty_ollama_query,
    _validate_ollama_rag_query,
    aestimate_tokens,
    parse_query_mode,
    parse_request_body,
)
from lightrag.api.utils_api import (
    ManagedStreamingResponse,
    UpstreamStreamCancelled,
    get_combined_auth_dependency,
    internal_server_error,
    iter_async_stream,
    make_once_stream_closer,
    stream_error_message,
)
from lightrag.constants import (
    DEFAULT_QUERY_PRIORITY,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PER_REQUEST,
    MAX_MODEL_NAME_CHARS,
    MAX_ROLE_CHARS,
)
from lightrag.utils import is_truncated_response, logger

# Roles whose text is an instruction to the model rather than a turn of the
# conversation. "developer" is the name newer OpenAI models use for "system".
_INSTRUCTION_ROLES = frozenset({"system", "developer"})

# Same marker the Ollama chat route uses to recognize Open WebUI's title and
# tag generation requests, which must reach the LLM directly.
_OPEN_WEBUI_TASK_PATTERN = re.compile(r"\n<chat_history>\nUSER:", re.MULTILINE)

# A content-part list is bounded by count here and by total length in
# OpenAIChatMessage; the count alone keeps a list of empty parts cheap.
_MAX_CONTENT_PARTS = 64


class OpenAIContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = Field(max_length=MAX_ROLE_CHARS)
    text: Optional[str] = Field(default=None, max_length=MAX_MESSAGE_CHARS)


class OpenAIChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = Field(max_length=MAX_ROLE_CHARS)
    content: Union[
        Annotated[str, Field(max_length=MAX_MESSAGE_CHARS)],
        List[OpenAIContentPart],
        None,
    ] = None

    @model_validator(mode="after")
    def _check_content(self) -> "OpenAIChatMessage":
        if isinstance(self.content, list):
            if len(self.content) > _MAX_CONTENT_PARTS:
                raise PayloadTooLargeError(
                    f"a message has {len(self.content)} content parts, over the "
                    f"{_MAX_CONTENT_PARTS} part limit"
                )
            for part in self.content:
                if part.type != "text":
                    raise ValueError(
                        f"content part type {part.type!r} is not supported; "
                        "only 'text' parts are accepted"
                    )
            length = len(self.text)
            if length > MAX_MESSAGE_CHARS:
                raise PayloadTooLargeError(
                    f"a message's text parts total {length} characters, over "
                    f"the {MAX_MESSAGE_CHARS} character limit"
                )
        return self

    @property
    def text(self) -> str:
        """The message text, with a content-part list joined in order."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text or "" for part in self.content)


class OpenAIStreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    include_usage: bool = False


# The modes a client may pick through the ``mode`` field. "context" is left to
# the message prefixes, whose context-only variants exist for every mode.
OpenAIQueryMode = Literal["naive", "local", "global", "hybrid", "mix", "bypass"]


def _split_openai_messages(
    messages: List[OpenAIChatMessage],
) -> tuple[str, str, list[dict[str, str]]]:
    """Return ``(query, instructions, history)`` as the handler forwards them.

    Instruction messages anywhere in the list are joined, in order, into one
    instruction text; the last message is the query; every other message is
    history, as ``{"role", "content"}`` with the text parts joined.
    """
    if not messages:
        return "", "", []
    instructions = "\n\n".join(
        m.text for m in messages[:-1] if m.role in _INSTRUCTION_ROLES and m.text
    )
    history = [
        {"role": m.role, "content": m.text}
        for m in messages[:-1]
        if m.role not in _INSTRUCTION_ROLES
    ]
    return messages[-1].text, instructions, history


class OpenAIChatCompletionRequest(BaseModel):
    """The subset of the Chat Completions request LightRAG acts on.

    Unknown fields (``temperature``, ``max_tokens``, ``user``, ...) are accepted
    and ignored: the provider settings come from the server's configuration.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(max_length=MAX_MODEL_NAME_CHARS)
    messages: List[OpenAIChatMessage] = Field(max_length=MAX_MESSAGES_PER_REQUEST)
    stream: bool = False
    stream_options: Optional[OpenAIStreamOptions] = None
    mode: Optional[OpenAIQueryMode] = None

    @model_validator(mode="after")
    def _bound_aggregate_text(self) -> "OpenAIChatCompletionRequest":
        query, instructions, history = _split_openai_messages(self.messages)
        _bound_input_chars(
            count_conversation_input_chars(query, instructions or None, history)
        )
        return self


def _resolve_mode(
    query: str, requested: Optional[str]
) -> tuple[str, SearchMode, bool, Optional[str]]:
    """Apply the message prefix, falling back to the ``mode`` field.

    A prefix in the message wins over the field, because it is the more
    specific, per-message choice.
    """
    cleaned, mode, only_need_context, user_prompt = parse_query_mode(query)
    had_prefix = cleaned != query or user_prompt is not None
    if not had_prefix and requested is not None:
        mode = SearchMode.global_ if requested == "global" else SearchMode(requested)
    return cleaned, mode, only_need_context, user_prompt


def _sse(data: Any) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"data: {payload}\n\n"


class OpenAIAPI:
    def __init__(self, rag: LightRAG, top_k: int = 60, api_key: Optional[str] = None):
        self.rag = rag
        self.top_k = top_k
        self.api_key = api_key
        self.router = APIRouter(tags=["openai"])
        self.setup_routes()

    @property
    def server_infos(self):
        # Read per request rather than stored: the model name is the one the
        # Ollama routes report, and the server fills it in from configuration.
        return self.rag.ollama_server_infos

    def _model_card(self) -> dict[str, Any]:
        return {
            "id": self.server_infos.LIGHTRAG_MODEL,
            "object": "model",
            "created": 0,
            "owned_by": "lightrag",
        }

    def _query_role_kwargs(self, system_prompt: str) -> dict[str, Any]:
        role_kwargs = (
            dict(self.rag.role_llm_kwargs["query"])
            if self.rag.role_llm_kwargs["query"] is not None
            else dict(self.rag.llm_model_kwargs)
        )
        if system_prompt:
            role_kwargs["system_prompt"] = system_prompt
        return role_kwargs

    def setup_routes(self):
        # OpenAI clients send the API key as a bearer token. Whether these
        # routes need credentials at all is WHITELIST_PATHS' decision; unlike
        # /api/*, /v1/* is not in its default.
        combined_auth = get_combined_auth_dependency(
            self.api_key, accept_bearer_api_key=True
        )

        @self.router.get("/models", dependencies=[Depends(combined_auth)])
        async def list_models():
            """List the LightRAG model, as an OpenAI-compatible server."""
            return {"object": "list", "data": [self._model_card()]}

        @self.router.get(
            "/models/{model_id:path}", dependencies=[Depends(combined_auth)]
        )
        async def retrieve_model(model_id: str):
            """Describe the LightRAG model; any other id is 404."""
            if model_id != self.server_infos.LIGHTRAG_MODEL:
                raise HTTPException(
                    status_code=404, detail=f"The model '{model_id}' does not exist"
                )
            return self._model_card()

        @self.router.post("/chat/completions", dependencies=[Depends(combined_auth)])
        async def chat_completions(raw_request: Request):
            """Answer a Chat Completions request with a LightRAG query.

            The last user message is the query and the earlier messages its
            history. Pick the query mode with a message prefix (``/local``,
            ``/bypass``, ...) or the non-standard ``mode`` field. With
            ``stream: true`` the answer is sent as Server-Sent Events ending in
            ``data: [DONE]``.
            """
            try:
                request = await parse_request_body(
                    raw_request, OpenAIChatCompletionRequest
                )
                messages = request.messages
                if not messages:
                    raise HTTPException(status_code=400, detail="No messages provided")
                if messages[-1].role != "user":
                    raise HTTPException(
                        status_code=400, detail="Last message must be from user role"
                    )

                query, instructions, history = _split_openai_messages(messages)
                cleaned_query, mode, only_need_context, user_prompt = _resolve_mode(
                    query, request.mode
                )
                _require_nonempty_ollama_query(cleaned_query)

                prompt_tokens = await aestimate_tokens(
                    "\n".join(
                        [instructions, *(m["content"] for m in history), cleaned_query]
                    )
                )

                direct_llm = mode == SearchMode.bypass or bool(
                    _OPEN_WEBUI_TASK_PATTERN.search(cleaned_query)
                )
                if direct_llm:
                    response = await (self.rag.role_llm_funcs["query"])(
                        cleaned_query,
                        stream=request.stream,
                        history_messages=history,
                        _priority=DEFAULT_QUERY_PRIORITY,
                        **self._query_role_kwargs(instructions),
                    )
                else:
                    cleaned_query = _validate_ollama_rag_query(cleaned_query)
                    combined_prompt = "\n\n".join(
                        p for p in (instructions, user_prompt) if p
                    )
                    param = QueryParam(
                        mode=mode.value,
                        stream=request.stream,
                        only_need_context=only_need_context,
                        conversation_history=history,
                        top_k=self.top_k,
                        **({"user_prompt": combined_prompt} if combined_prompt else {}),
                    )
                    response = await self.rag.aquery(cleaned_query, param=param)

                completion_id = f"chatcmpl-{uuid.uuid4().hex}"
                created = int(time.time())
                model = self.server_infos.LIGHTRAG_MODEL

                if not request.stream:
                    text = str(response) if response else "No response generated"
                    completion_tokens = await aestimate_tokens(text)
                    return {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": _done_reason(response),
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }

                include_usage = bool(
                    request.stream_options and request.stream_options.include_usage
                )
                return self._stream_response(
                    response,
                    completion_id=completion_id,
                    created=created,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    include_usage=include_usage,
                )
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"OpenAI chat completion error: {e!s}", exc_info=True)
                raise internal_server_error(e)

    def _stream_response(
        self,
        response: Any,
        *,
        completion_id: str,
        created: int,
        model: str,
        prompt_tokens: int,
        include_usage: bool,
    ) -> ManagedStreamingResponse:
        close_upstream = (
            make_once_stream_closer(response) if not isinstance(response, str) else None
        )

        def chunk(delta: dict[str, Any], finish_reason: Optional[str] = None) -> str:
            return _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish_reason}
                    ],
                }
            )

        async def stream_generator():
            total = ""
            finish_reason = _done_reason(response)
            yield chunk({"role": "assistant", "content": ""})

            if isinstance(response, str):
                total = response
                if response:
                    yield chunk({"content": response})
            else:
                chunks = iter_async_stream(
                    response, close_stream=close_upstream, wrap_upstream_cancel=True
                )
                try:
                    async for piece in chunks:
                        if is_truncated_response(piece):
                            finish_reason = "length"
                        if piece:
                            total += piece
                            yield chunk({"content": piece})
                except asyncio.CancelledError:
                    logger.info("OpenAI chat completion stream was cancelled")
                    raise
                except (UpstreamStreamCancelled, Exception) as e:
                    if isinstance(e, UpstreamStreamCancelled):
                        message = "Stream was cancelled by server"
                        logger.error(f"Stream error: {message}")
                    else:
                        message = stream_error_message(
                            e, "Stream error: provider error"
                        )
                    # OpenAI SDKs raise an APIError on an "error" event.
                    yield _sse({"error": {"message": message, "type": "server_error"}})
                    return
                finally:
                    await chunks.aclose()

            yield chunk({}, finish_reason)
            if include_usage:
                completion_tokens = await aestimate_tokens(total)
                yield _sse(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }
                )
            yield _sse("[DONE]")

        stream = stream_generator()
        close_stream = make_once_stream_closer(stream)

        async def _close():
            try:
                await close_stream()
            finally:
                if close_upstream is not None:
                    await close_upstream()

        return ManagedStreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
            on_close=_close,
        )
