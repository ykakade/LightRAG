"""OpenAI-compatible chat and model routes for the LightRAG API server."""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from datetime import datetime
from typing import Any, List, Literal, Optional

import numpy as np

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from lightrag import LightRAG, QueryParam
from lightrag.base import OllamaServerInfos
from lightrag.api.input_limits import count_conversation_input_chars
from lightrag.api.routers.ollama_api import (
    SearchMode,
    _bound_input_chars,
    _done_reason,
    _model_input_text,
    _require_nonempty_ollama_query,
    _validate_ollama_rag_query,
    aestimate_tokens,
    is_openwebui_metadata_task,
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
    MAX_EMBEDDING_INPUTS,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PER_REQUEST,
    MAX_MODEL_NAME_CHARS,
    MAX_ROLE_CHARS,
)
from lightrag.utils import (
    EmbeddingFunc,
    is_truncated_response,
    logger,
    run_in_tokenizer_executor,
)


class StreamOptions(BaseModel):
    include_usage: bool = False


class OpenAIMessage(BaseModel):
    role: str = Field(max_length=MAX_ROLE_CHARS)
    content: str = Field(max_length=MAX_MESSAGE_CHARS)

    @field_validator("content", mode="before")
    @classmethod
    def _normalize_content(cls, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Each content part must be an object.")
                part_type = part.get("type")
                if part_type != "text":
                    raise ValueError(
                        "Only text content parts are supported; image parts are not accepted."
                    )
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError(
                        "Text content parts must include a string 'text' field."
                    )
                texts.append(text)
            return "".join(texts)
        raise ValueError(
            "Message content must be a string or a list of text content parts."
        )


# Roles whose content is an instruction to the model, not a conversation turn.
# ``developer`` replaces ``system`` for newer OpenAI models and SDKs.
_INSTRUCTION_ROLES = frozenset({"system", "developer"})


def _split_openai_messages(
    messages: List[OpenAIMessage],
) -> tuple[str, list[dict[str, str]], str]:
    """Return the query, the conversation history and the joined instructions.

    Instruction messages (``system``, ``developer``) are kept out of the
    history: the caller forwards them as ``user_prompt`` or ``system_prompt``.
    """
    if not messages:
        return "", [], ""
    query = messages[-1].content
    history: list[dict[str, str]] = []
    system_parts: list[str] = []
    for message in messages[:-1]:
        if message.role in _INSTRUCTION_ROLES:
            if message.content:
                system_parts.append(message.content)
            continue
        history.append({"role": message.role, "content": message.content})
    return query, history, "\n\n".join(system_parts)


def _merge_user_prompt(
    system_prompt: str, parsed_user_prompt: Optional[str]
) -> Optional[str]:
    parts = [part for part in (system_prompt, parsed_user_prompt) if part]
    if not parts:
        return None
    return "\n\n".join(parts)


class OpenAIChatRequest(BaseModel):
    model: str = Field(max_length=MAX_MODEL_NAME_CHARS)
    messages: List[OpenAIMessage] = Field(max_length=MAX_MESSAGES_PER_REQUEST)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    mode: Optional[SearchMode] = None

    @model_validator(mode="after")
    def _bound_aggregate_text(self) -> "OpenAIChatRequest":
        query, history, system_prompt = _split_openai_messages(self.messages)
        _bound_input_chars(
            count_conversation_input_chars(query, system_prompt, history)
        )
        return self


class OpenAIEmbeddingRequest(BaseModel):
    """Body of ``POST /v1/embeddings``.

    ``input_type`` is a LightRAG extension (the name Voyage and Cohere use):
    on a server whose embedding model is asymmetric it selects the query or
    the document side, exactly as LightRAG embeds its own queries and
    chunks. A symmetric model ignores it.
    """

    model: str = Field(max_length=MAX_MODEL_NAME_CHARS)
    input: List[str] = Field(min_length=1, max_length=MAX_EMBEDDING_INPUTS)
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Optional[int] = Field(default=None, ge=1)
    input_type: Literal["document", "query"] = "document"

    @field_validator("input", mode="before")
    @classmethod
    def _normalize_input(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            raise ValueError("'input' must be a string or a list of strings.")
        for item in value:
            if not isinstance(item, str):
                # OpenAI also accepts token-id arrays, but those ids belong to
                # OpenAI's tokenizer and mean nothing to the configured model.
                raise ValueError(
                    "Only text inputs are supported; token-array inputs are "
                    "not accepted."
                )
            if not item:
                raise ValueError("'input' must not contain empty strings.")
        return value

    @model_validator(mode="after")
    def _bound_aggregate_text(self) -> "OpenAIEmbeddingRequest":
        _bound_input_chars(sum(len(text) for text in self.input))
        return self


def _count_embedding_tokens(
    embedding_func: EmbeddingFunc,
    content_tokenizer: Any,
    texts: List[str],
    input_type: str,
) -> List[int]:
    """Count each input as the binding sends it, its ``input_type`` prefix included."""
    counter = embedding_func.resolve_tokenizer(content_tokenizer)
    prefix = (
        embedding_func.query_prefix
        if input_type == "query"
        else embedding_func.document_prefix
    ) or ""
    return [counter.count(prefix + text) for text in texts]


def _encode_embedding(vector: Any, encoding_format: str) -> list[float] | str:
    if encoding_format == "base64":
        # OpenAI's base64 format: little-endian float32, which is what its
        # SDKs decode with ``np.frombuffer(..., dtype="float32")``.
        raw = np.asarray(vector, dtype="<f4").tobytes()
        return base64.b64encode(raw).decode("ascii")
    return np.asarray(vector, dtype=float).tolist()


class OpenAIModel(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "lightrag"


class OpenAIModelList(BaseModel):
    object: str = "list"
    data: List[OpenAIModel]


def _model_created_timestamp(model_infos: Any) -> int:
    created_at = getattr(model_infos, "LIGHTRAG_CREATED_AT", None)
    if isinstance(created_at, str) and created_at:
        try:
            return int(
                datetime.fromisoformat(created_at.replace("Z", "+00:00")).timestamp()
            )
        except ValueError:
            pass
    return int(time.time())


class OpenAIAPI:
    def __init__(self, rag: LightRAG, top_k: int = 60, api_key: Optional[str] = None):
        self.rag = rag
        self.ollama_server_infos = (
            getattr(rag, "ollama_server_infos", None) or OllamaServerInfos()
        )
        self.top_k = top_k
        self.api_key = api_key
        self.router = APIRouter(tags=["openai"])
        self.setup_routes()

    def setup_routes(self):
        combined_auth = get_combined_auth_dependency(
            self.api_key, accept_bearer_api_key=True
        )

        @self.router.get("/models", dependencies=[Depends(combined_auth)])
        async def list_models():
            """List the simulated LightRAG model using the OpenAI model schema."""
            return OpenAIModelList(
                data=[
                    OpenAIModel(
                        id=self.ollama_server_infos.LIGHTRAG_MODEL,
                        created=_model_created_timestamp(self.ollama_server_infos),
                    )
                ]
            )

        @self.router.post(
            "/chat/completions",
            dependencies=[Depends(combined_auth)],
            include_in_schema=True,
        )
        async def chat_completions(raw_request: Request):
            """Run an OpenAI chat completion through LightRAG or the query LLM."""
            try:
                request = await parse_request_body(raw_request, OpenAIChatRequest)

                messages = request.messages
                if not messages:
                    raise HTTPException(status_code=400, detail="No messages provided")
                if messages[-1].role != "user":
                    raise HTTPException(
                        status_code=400, detail="Last message must be from user role"
                    )

                query, conversation_history, system_prompt = _split_openai_messages(
                    messages
                )
                cleaned_query, mode, only_need_context, parsed_user_prompt = (
                    parse_query_mode(query)
                )

                if request.mode is not None:
                    if request.mode == SearchMode.context:
                        mode = SearchMode.mix
                        only_need_context = True
                    else:
                        mode = request.mode
                        only_need_context = False

                _require_nonempty_ollama_query(cleaned_query)

                user_prompt = _merge_user_prompt(system_prompt, parsed_user_prompt)
                # Everything the caller sent the model: instructions, history
                # and query. Retrieved context is not counted; no estimate
                # here can see it.
                prompt_tokens = await aestimate_tokens(
                    _model_input_text(
                        user_prompt,
                        *(turn["content"] for turn in conversation_history),
                        cleaned_query,
                    )
                )
                model_name = self.ollama_server_infos.LIGHTRAG_MODEL
                completion_id = f"chatcmpl-{uuid.uuid4().hex}"
                created = int(time.time())

                param_dict = {
                    "mode": mode.value,
                    "stream": request.stream,
                    "only_need_context": only_need_context,
                    "conversation_history": conversation_history,
                    "top_k": self.top_k,
                }
                if user_prompt is not None:
                    param_dict["user_prompt"] = user_prompt
                query_param = QueryParam(**param_dict)

                def _build_usage(completion_tokens: int) -> dict[str, int]:
                    return {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    }

                def _chunk(
                    delta: dict[str, Any],
                    finish_reason: Optional[str] = None,
                ) -> dict[str, Any]:
                    return {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }

                include_usage = bool(
                    request.stream_options and request.stream_options.include_usage
                )

                # /bypass, and Open WebUI's title/tag generation tasks (as on
                # the Ollama routes), go to the query LLM without retrieval.
                direct_llm = mode == SearchMode.bypass or is_openwebui_metadata_task(
                    cleaned_query
                )

                async def _call_query_llm(stream: bool):
                    # role_llm_funcs["query"] already binds the role's effective kwargs;
                    # pass only per-request overrides so they cannot shadow them.
                    call_kwargs: dict[str, Any] = {}
                    if user_prompt:
                        call_kwargs["system_prompt"] = user_prompt
                    return await (self.rag.role_llm_funcs["query"])(
                        cleaned_query,
                        stream=stream,
                        history_messages=conversation_history,
                        _priority=DEFAULT_QUERY_PRIORITY,
                        **call_kwargs,
                    )

                if request.stream:
                    if direct_llm:
                        response = await _call_query_llm(stream=True)
                    else:
                        cleaned_query = _validate_ollama_rag_query(cleaned_query)
                        response = await self.rag.aquery(
                            cleaned_query, param=query_param
                        )

                    close_upstream = (
                        make_once_stream_closer(response)
                        if not isinstance(response, str)
                        else None
                    )

                    async def stream_generator():
                        total_response = ""
                        finish_reason = _done_reason(response)
                        role_sent = False

                        if isinstance(response, str):
                            total_response = str(response)
                            role_sent = True
                            yield f"data: {json.dumps(_chunk({'role': 'assistant', 'content': total_response}), ensure_ascii=False)}\n\n"
                        else:
                            chunks = iter_async_stream(
                                response,
                                close_stream=close_upstream,
                                wrap_upstream_cancel=True,
                            )
                            try:
                                async for chunk in chunks:
                                    if is_truncated_response(chunk):
                                        finish_reason = "length"
                                    if chunk:
                                        total_response += chunk
                                        delta: dict[str, Any] = {"content": chunk}
                                        if not role_sent:
                                            delta["role"] = "assistant"
                                            role_sent = True
                                        yield f"data: {json.dumps(_chunk(delta), ensure_ascii=False)}\n\n"
                            except asyncio.CancelledError:
                                logger.info("OpenAI chat stream was cancelled")
                                raise
                            except (UpstreamStreamCancelled, Exception) as e:
                                if isinstance(e, UpstreamStreamCancelled):
                                    error_msg = "Stream was cancelled by server"
                                    logger.error(f"Stream error: {error_msg}")
                                else:
                                    error_msg = stream_error_message(
                                        e, "Stream error: provider error"
                                    )
                                error_data = {
                                    "error": {
                                        "message": error_msg,
                                        "type": "server_error",
                                        "param": None,
                                        "code": None,
                                    }
                                }
                                yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
                                yield "data: [DONE]\n\n"
                                return
                            finally:
                                await chunks.aclose()

                        if not role_sent:
                            yield f"data: {json.dumps(_chunk({'role': 'assistant', 'content': ''}), ensure_ascii=False)}\n\n"

                        completion_tokens = await aestimate_tokens(total_response)
                        yield f"data: {json.dumps(_chunk({}, finish_reason), ensure_ascii=False)}\n\n"
                        if include_usage:
                            usage_data = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "usage": _build_usage(completion_tokens),
                            }
                            yield f"data: {json.dumps(usage_data, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"

                    stream = stream_generator()
                    close_stream = make_once_stream_closer(stream)

                    async def _close_chat_stream():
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
                            "Content-Type": "text/event-stream",
                            "X-Accel-Buffering": "no",
                        },
                        on_close=_close_chat_stream,
                    )

                if direct_llm:
                    response_text = await _call_query_llm(stream=False)
                else:
                    cleaned_query = _validate_ollama_rag_query(cleaned_query)
                    response_text = await self.rag.aquery(
                        cleaned_query, param=query_param
                    )

                finish_reason = _done_reason(response_text)
                if not response_text:
                    response_text = "No response generated"
                response_text = str(response_text)
                completion_tokens = await aestimate_tokens(response_text)

                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": response_text,
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": _build_usage(completion_tokens),
                }
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"OpenAI chat error: {str(e)}", exc_info=True)
                raise internal_server_error(e)

        @self.router.post(
            "/embeddings",
            dependencies=[Depends(combined_auth)],
            include_in_schema=True,
        )
        async def embeddings(raw_request: Request):
            """Embed text with the server's configured embedding model.

            The vectors come from the same model, dimension and query/document
            prefixes LightRAG indexes with, so a client can compare them with
            what LightRAG stores. ``model`` must name that embedding model.
            """
            try:
                request = await parse_request_body(raw_request, OpenAIEmbeddingRequest)

                embedding_func = getattr(self.rag, "embedding_func", None)
                if embedding_func is None:
                    raise HTTPException(
                        status_code=503,
                        detail="No embedding model is configured on this server.",
                    )
                served_model = embedding_func.model_name
                # Vectors from another model would be silently incomparable,
                # so a name that does not match is refused, not ignored.
                if served_model and request.model != served_model:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"The model '{request.model}' does not exist on this "
                            f"server; its embedding model is '{served_model}'."
                        ),
                    )
                if (
                    request.dimensions is not None
                    and request.dimensions != embedding_func.embedding_dim
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"dimensions={request.dimensions} is not available: "
                            "this server's embedding model returns "
                            f"{embedding_func.embedding_dim}-dimensional vectors."
                        ),
                    )

                texts = request.input
                token_counts = await run_in_tokenizer_executor(
                    _count_embedding_tokens,
                    embedding_func,
                    getattr(self.rag, "tokenizer", None),
                    texts,
                    request.input_type,
                )
                token_limit = getattr(self.rag, "embedding_token_limit", None)
                if token_limit is not None and token_limit > 0:
                    for index, count in enumerate(token_counts):
                        if count > token_limit:
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    f"input[{index}] is {count} tokens, over the "
                                    f"{token_limit}-token limit of the embedding "
                                    "model."
                                ),
                            )

                batch_size = max(1, int(getattr(self.rag, "embedding_batch_num", 1)))
                batches = [
                    texts[start : start + batch_size]
                    for start in range(0, len(texts), batch_size)
                ]
                # Query priority: a caller is waiting on the answer, so these
                # calls go ahead of ingestion in the shared embedding queue.
                results = await asyncio.gather(
                    *(
                        embedding_func(
                            batch,
                            context=request.input_type,
                            _priority=DEFAULT_QUERY_PRIORITY,
                        )
                        for batch in batches
                    )
                )
                vectors = [vector for result in results for vector in result]

                prompt_tokens = sum(token_counts)
                return {
                    "object": "list",
                    "data": [
                        {
                            "object": "embedding",
                            "index": index,
                            "embedding": _encode_embedding(
                                vector, request.encoding_format
                            ),
                        }
                        for index, vector in enumerate(vectors)
                    ],
                    "model": served_model or request.model,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "total_tokens": prompt_tokens,
                    },
                }
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"OpenAI embeddings error: {str(e)}", exc_info=True)
                raise internal_server_error(e)
