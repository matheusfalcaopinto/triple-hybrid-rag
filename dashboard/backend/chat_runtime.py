"""Dashboard chat streaming runtime with real agent selector dispatch."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing, suppress
from dataclasses import dataclass
from typing import Any

from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry
from triple_hybrid_rag.chat.agent_service import (
    ChatAgentExecutionService,
    ChatAgentMode,
    ChatAgentRequest,
    parse_chat_agent_mode,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import SubjectContext
from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
    LangGraphCheckpointManager,
    LangGraphPostgresCheckpointStore,
)
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest

ProviderFactory = Callable[..., Any]
CanonicalRunner = Callable[..., Awaitable[Mapping[str, Any]] | Mapping[str, Any]]
HistoryRecorder = Callable[..., Awaitable[Mapping[str, Any]] | Mapping[str, Any]]
SSEFrame = Callable[[str, dict[str, Any]], str]


@dataclass(frozen=True)
class DashboardChatRuntimeDeps:
    """Dependencies supplied by the FastAPI layer without importing the app."""

    config: RAGConfig
    request: Any
    tenant_id: str
    subject_id: str
    db_pool: Any | None
    policy_service: Any | None
    canonical_query_runner: CanonicalRunner
    retrieval_request_cls: type[Any]
    sse_frame: SSEFrame
    history_recorder: HistoryRecorder | None = None
    provider_factory: ProviderFactory | None = None
    workflow_database_url: str | None = None


async def chat_stream_events(
    *,
    query: str,
    agent: str,
    collection: str,
    thread_id: str | None,
    deps: DashboardChatRuntimeDeps,
) -> AsyncGenerator[str, None]:
    """Execute the selected chat mode and yield SSE frames."""

    mode = parse_chat_agent_mode(agent)
    if mode is ChatAgentMode.DEFAULT:
        async with aclosing(
            _canonical_chat_events(
                query=query,
                mode=mode,
                collection=collection,
                deps=deps,
            )
        ) as events:
            async for frame in events:
                yield frame
        return
    if not bool(getattr(deps.config, "rag_agentic_rag_enabled", False)):
        async for frame in _disabled_agent_events(query=query, mode=mode, deps=deps):
            yield frame
        return

    service = build_chat_agent_service(deps, mode=mode, collection=collection)
    effective_thread_id = _effective_thread_id(deps, thread_id)
    request = ChatAgentRequest(
        query=query,
        tenant_id=deps.tenant_id,
        agent=mode.value,
        collection=collection,
        subject_id=deps.subject_id,
        thread_id=effective_thread_id,
        metadata={
            "checkpoint_backend": _checkpoint_backend(deps, effective_thread_id),
            "provider_configured": deps.provider_factory is not None,
        },
    )
    async for event in service.stream(request):
        yield deps.sse_frame(event.event, event.to_sse_payload())


async def _disabled_agent_events(
    *, query: str, mode: ChatAgentMode, deps: DashboardChatRuntimeDeps
) -> AsyncGenerator[str, None]:
    metadata = {
        "surface": "bidirectional_chat",
        "agent": mode.value,
        "tenant_id": deps.tenant_id,
        "reason": "agent_disabled",
    }
    yield deps.sse_frame("metadata", {"event": "metadata", **metadata})
    yield deps.sse_frame(
        "error",
        {
            "event": "error",
            "reason": "agent_disabled",
            "error": "rag_agentic_rag_enabled is disabled",
            "query": query,
            "complete": False,
            "done": True,
            "stream_metadata": {"terminal": True, **metadata},
        },
    )


async def _canonical_chat_events(
    *,
    query: str,
    mode: ChatAgentMode,
    collection: str,
    deps: DashboardChatRuntimeDeps,
) -> AsyncGenerator[str, None]:
    streaming = bool(getattr(deps.config, "rag_answer_streaming_enabled", False))
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=16)

    async def token(text: str) -> None:
        await queue.put(("token", text))

    async def produce() -> None:
        try:
            async with asyncio.timeout(_chat_deadline_seconds(deps.config)):
                kwargs = {"on_token": token} if streaming else {}
                payload = deps.canonical_query_runner(
                    deps.retrieval_request_cls(
                        query=query,
                        tenant_id=deps.tenant_id,
                        collection=collection,
                        explain=True,
                    ),
                    deps.request,
                    deps.db_pool,
                    deps.policy_service,
                    **kwargs,
                )
                if inspect.isawaitable(payload):
                    payload = await payload
                payload = dict(payload)
                if deps.history_recorder is not None:
                    history = deps.history_recorder(
                        query,
                        int(payload.get("total_results", 0) or 0),
                        tenant_id=deps.tenant_id,
                        trace_id=payload.get("trace_id"),
                    )
                    if inspect.isawaitable(history):
                        await history
                await queue.put(("result", payload))
        except TimeoutError as exc:
            await queue.put(
                (
                    "error",
                    _terminal_error_payload(
                        query=query,
                        exc=exc,
                        reason="chat execution exceeded runtime latency budget",
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 - terminal SSE error, without raw exception content
            await queue.put(
                ("error", _terminal_error_payload(query=query, exc=exc, reason=type(exc).__name__))
            )

    producer = asyncio.create_task(produce())
    token_count = 0
    try:
        while True:
            event, payload = await queue.get()
            if event == "token":
                token_count += 1
                yield deps.sse_frame("token", {"token": payload, "provisional": True})
                continue
            if event == "error":
                yield deps.sse_frame("error", {**payload, "discard_partial": True})
                return
            break
    finally:
        if not producer.done():
            producer.cancel()
        with suppress(asyncio.CancelledError):
            await producer

    if streaming and payload.get("generation_status") == "provider_error":
        generation = payload.get("metadata", {}).get("answer_generation", {})
        yield deps.sse_frame(
            "error",
            {
                "event": "error",
                "reason": generation.get("reason") or "provider_error",
                "error": generation.get("error") or "ProviderError",
                "query": query,
                "discard_partial": True,
                "complete": False,
                "done": True,
                "trace_id": payload.get("trace_id"),
                "stream_metadata": {"terminal": True},
            },
        )
        return

    text = _stream_answer_text(payload)
    if token_count == 0:
        yield deps.sse_frame("token", {"token": text})
        token_count = 1
    metadata: dict[str, Any] = {"terminal": True, "done": True}
    if streaming:
        generation = payload.get("metadata", {}).get("answer_generation", {})
        metadata.update(
            {"replace_provisional": True, "mode": generation.get("streaming_mode", "buffered")}
        )
    if mode is not ChatAgentMode.DEFAULT:
        metadata.update({"surface": "bidirectional_chat", "agent": mode.value})
    complete_payload = {
        **payload,
        "answer": payload.get("answer", "") if streaming else payload.get("answer") or text,
        "complete": True,
        "done": True,
        "event": "complete",
        "query": query,
        "tenant_id": deps.tenant_id,
        "token_count": token_count,
        "stream_metadata": metadata,
    }
    yield deps.sse_frame("complete", complete_payload)
    yield deps.sse_frame(
        "done",
        {
            "query": query,
            "complete": True,
            "done": True,
            "event": "done",
            "stream_metadata": {"terminal": True, **metadata},
        },
    )


def build_chat_agent_service(
    deps: DashboardChatRuntimeDeps,
    *,
    mode: ChatAgentMode,
    collection: str,
) -> ChatAgentExecutionService:
    """Create a chat service wired to dashboard canonical retrieval and providers."""

    return ChatAgentExecutionService(
        config=deps.config,
        llm_fn=_provider_llm(deps) if mode is not ChatAgentMode.DEFAULT else None,
        default_runner=_default_runner(deps, collection=collection),
        tool_registry=_tool_registry(deps, collection=collection),
        checkpoint_manager=_checkpoint_manager(deps, collection=collection),
        capability_gate=_capability_gate(deps.config),
    )


def _default_runner(
    deps: DashboardChatRuntimeDeps, *, collection: str
) -> Callable[[ChatAgentRequest], Awaitable[Mapping[str, Any]]]:
    async def run(request: ChatAgentRequest) -> Mapping[str, Any]:
        request_data = deps.retrieval_request_cls(
            query=request.query,
            tenant_id=request.tenant_id,
            collection=collection,
            explain=True,
        )
        payload = deps.canonical_query_runner(
            request_data,
            deps.request,
            deps.db_pool,
            deps.policy_service,
        )
        if inspect.isawaitable(payload):
            payload = await payload
        payload = dict(payload)
        if deps.history_recorder is not None:
            history = deps.history_recorder(
                request.query,
                int(payload.get("total_results", 0) or 0),
                tenant_id=request.tenant_id,
                trace_id=payload.get("trace_id"),
            )
            if inspect.isawaitable(history):
                await history
        return payload

    return run


def _tool_registry(deps: DashboardChatRuntimeDeps, *, collection: str) -> ToolRegistry:
    registry = ToolRegistry(
        agent_tool_assignments={
            ChatAgentMode.RESEARCHER.value: ["retrieve"],
            ChatAgentMode.CRITIC.value: ["retrieve"],
        }
    )

    async def retrieve(input_text: str) -> dict[str, Any]:
        service = CanonicalRetrievalService(
            config=deps.config,
            pool=deps.db_pool,
            policy_service=deps.policy_service,
        )
        try:
            result = await service.retrieve(
                RetrievalServiceRequest(
                    query=input_text,
                    tenant_id=deps.tenant_id,
                    collection=collection,
                    subject=SubjectContext(
                        subject_id=deps.subject_id,
                        allowed_tenant_ids=(deps.tenant_id,),
                    ),
                    explain=True,
                )
            )
        finally:
            close = getattr(service, "close", None)
            if callable(close):
                maybe_closed = close()
                if inspect.isawaitable(maybe_closed):
                    await maybe_closed
        metadata = dict(getattr(result, "metadata", {}) or {})
        return {
            "origin": "canonical_retrieval_service",
            "tenant_id": deps.tenant_id,
            "collection": collection,
            "query": input_text,
            "results": [_result_contract(item) for item in getattr(result, "results", [])],
            "evidence": metadata.get("evidence") or [],
            "citations": metadata.get("citations") or [],
            "trace_id": metadata.get("trace_id"),
        }

    registry.register(
        name="retrieve",
        description="Retrieve local tenant-scoped evidence with the canonical hybrid retrieval service.",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=retrieve,
        capabilities=("chat.agentic.retrieve",),
    )
    return registry


def _provider_llm(deps: DashboardChatRuntimeDeps) -> Callable[[str], Awaitable[str]]:
    async def run(prompt: str) -> str:
        if deps.provider_factory is None:
            raise RuntimeError("chat agent provider is not configured")
        provider = deps.provider_factory(config=deps.config, tenant_id=deps.tenant_id)
        try:
            generate = getattr(provider, "generate", None)
            if callable(generate):
                response = generate(prompt, tenant_id=deps.tenant_id, context=())
                if inspect.isawaitable(response):
                    response = await response
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("chat provider returned an empty or invalid response")
                return response
            stream_generate = getattr(provider, "stream_generate", None)
            if callable(stream_generate):
                stream = stream_generate(query=prompt, tenant_id=deps.tenant_id)
                if inspect.isawaitable(stream):
                    stream = await stream
                parts: list[str] = []
                async for token in stream:
                    if not isinstance(token, str):
                        raise ValueError("chat provider returned an invalid stream token")
                    parts.append(token)
                response = "".join(parts)
                if not response.strip():
                    raise ValueError("chat provider returned an empty stream")
                return response
            raise RuntimeError("chat agent provider does not implement generate")
        finally:
            close = getattr(provider, "close", None)
            if callable(close):
                closed = close()
                if inspect.isawaitable(closed):
                    await closed

    return run


def _checkpoint_manager(
    deps: DashboardChatRuntimeDeps, *, collection: str = "general"
) -> LangGraphCheckpointManager | None:
    if not bool(getattr(deps.config, "rag_agentic_rag_checkpointing_enabled", False)):
        return None
    database_url = str(getattr(deps.config, "database_url", "") or "")
    if not database_url:
        return None
    if not _postgres_checkpoint_dependency_available():
        return None
    namespace = _checkpoint_namespace(deps, collection=collection)
    store = LangGraphPostgresCheckpointStore.from_config(
        deps.config,
        checkpoint_ns=namespace,
        tenant_id=deps.tenant_id,
        database_url=deps.workflow_database_url,
    )
    return LangGraphCheckpointManager(
        config=deps.config,
        store=store,
        session_id=f"{namespace}:{hashlib.sha256(_session_id(deps).encode()).hexdigest()}",
    )


def _checkpoint_namespace(deps: DashboardChatRuntimeDeps, *, collection: str) -> str:
    if not deps.subject_id.strip() or not deps.tenant_id.strip() or not collection.strip():
        raise ValueError("chat checkpoints require authenticated subject, tenant and collection")
    binding = json.dumps(
        [deps.tenant_id, deps.subject_id, collection, configuration_fingerprint(deps.config)],
        separators=(",", ":"),
    )
    return f"chat_agentic_v2:{hashlib.sha256(binding.encode()).hexdigest()}"


def _checkpoint_backend(deps: DashboardChatRuntimeDeps, thread_id: str | None) -> str:
    if not bool(getattr(deps.config, "rag_agentic_rag_checkpointing_enabled", False)):
        return "disabled"
    if not thread_id:
        return "disabled_without_thread"
    if not getattr(deps.config, "database_url", ""):
        return "unconfigured"
    if not _postgres_checkpoint_dependency_available():
        return "dependency_unavailable"
    return "postgres"


def _effective_thread_id(deps: DashboardChatRuntimeDeps, thread_id: str | None) -> str | None:
    explicit = str(thread_id or "").strip()
    if explicit:
        return explicit
    session_id = _session_id(deps)
    return f"chat:{session_id}" if session_id else None


def _session_id(deps: DashboardChatRuntimeDeps) -> str:
    headers = getattr(deps.request, "headers", {}) or {}
    cookies = getattr(deps.request, "cookies", {}) or {}
    return str(
        headers.get("X-Session-ID")
        or cookies.get("thr_session_id")
        or getattr(getattr(deps.request, "state", None), "session_id", "")
        or "default"
    )


def _capability_gate(config: RAGConfig) -> dict[str, bool]:
    return {
        "chat.agentic.retrieve": bool(getattr(config, "rag_agentic_rag_enabled", False)),
    }


def _postgres_checkpoint_dependency_available() -> bool:
    try:
        return (
            importlib.util.find_spec("langgraph.checkpoint.postgres") is not None
            and importlib.util.find_spec("psycopg") is not None
        )
    except ModuleNotFoundError:
        return False


def _chat_deadline_seconds(config: RAGConfig) -> float:
    value = getattr(config, "rag_runtime_max_latency_ms", 5000)
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = 5000
    return max(0.001, parsed / 1000.0)


def _terminal_error_payload(
    *, query: str, exc: BaseException, reason: str | None = None
) -> dict[str, Any]:
    return {
        "event": "error",
        "reason": reason or _safe_stream_error(exc),
        "error": type(exc).__name__,
        "query": query,
        "complete": False,
        "done": True,
        "stream_metadata": {"terminal": True},
    }


def _safe_stream_error(exc: BaseException) -> str:
    text = str(exc).strip()
    if not text:
        return type(exc).__name__
    for token in ("sk-", "secret", "token", "password"):
        if token in text.lower():
            return type(exc).__name__
    return text


def _stream_answer_text(payload: Mapping[str, Any]) -> str:
    answer = str(payload.get("answer") or "").strip()
    if answer:
        return answer
    total_results = int(payload.get("total_results", 0) or 0)
    if payload.get("answer_status") == "retrieval_only":
        return f"Retrieval completed without answer generation. Showing {total_results} result(s)."
    return "Query completed."


def _result_contract(result: Any) -> dict[str, Any]:
    return {
        "chunk_id": _string_attr(result, "chunk_id"),
        "document_id": _string_attr(result, "document_id"),
        "occurrence_id": _string_attr(result, "occurrence_id"),
        "text": str(getattr(result, "text", "") or ""),
        "metadata": dict(getattr(result, "metadata", {}) or {}),
        "scores": {
            "lexical": _float_attr(result, "lexical_score"),
            "semantic": _float_attr(result, "semantic_score"),
            "graph": _float_attr(result, "graph_score"),
            "rrf": _float_attr(result, "rrf_score"),
            "rerank": _float_attr(result, "rerank_score"),
            "final": _float_attr(result, "final_score"),
        },
    }


def _string_attr(value: Any, name: str) -> str | None:
    item = getattr(value, name, None)
    return str(item) if item is not None else None


def _float_attr(value: Any, name: str) -> float | None:
    item = getattr(value, name, None)
    if item is None:
        return None
    try:
        return float(item)
    except (TypeError, ValueError):
        return None
