"""Durable autonomous orchestration loop runtime."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.agents.execution_binding import (
    configuration_fingerprint,
    interrupted_elapsed_ms,
)
from triple_hybrid_rag.agents.human_review import (
    HumanReviewStore,
    approved_human_review_action,
    require_human_review,
)
from triple_hybrid_rag.agents.orchestration_loop import (
    AutonomousOrchestrationLoop,
    InMemoryOrchestrationQueue,
    OrchestrationIterationResult,
    OrchestrationPlan,
    OrchestrationWorkItem,
    OrchestrationWriteResult,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.core.structured_output import (
    validate_json_schema,
    validate_json_schema_output,
)
from triple_hybrid_rag.graph.fact_promotion_db import upsert_evidence_links_on_connection
from triple_hybrid_rag.policy import RuntimeBudget, SubjectContext, TenantPolicyService
from triple_hybrid_rag.retrieval import service as retrieval_service
from triple_hybrid_rag.workflows import WorkflowJobState

LLMCallable = Callable[[str], str | Awaitable[str]]
RetrievalServiceFactory = Callable[..., object]


class LLMProviderProtocol(Protocol):
    def generate(
        self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()
    ) -> str | Awaitable[str]: ...

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int,
        json_schema: Mapping[str, object] | None = None,
    ) -> Any: ...


@dataclass(frozen=True)
class OrchestrationRuntimeRequest:
    """Tenant-scoped request accepted by the durable loop runtime."""

    objectives: tuple[str, ...]
    tenant_id: str
    subject_id: str
    collection: str = "general"
    metadata: Mapping[str, Any] | None = None


class DurableOrchestrationRuntime:
    """Run one bounded autonomous-loop iteration inside a workflow job step."""

    def __init__(
        self,
        *,
        config: RAGConfig,
        tenant_id: str,
        subject_id: str,
        collection: str,
        pool: Any,
        workflow_pool: Any | None = None,
        policy_service: TenantPolicyService | None = None,
        llm_provider: LLMProviderProtocol | None = None,
        llm_provider_factory: Callable[..., object] | None = None,
        retrieval_service_factory: RetrievalServiceFactory | None = None,
    ) -> None:
        if pool is None or not hasattr(pool, "acquire"):
            raise RuntimeError("dependency_unavailable: orchestration loop requires a DB pool")
        if not tenant_id.strip() or not subject_id.strip() or not collection.strip():
            raise ValueError("tenant_id, subject_id, and collection are required")
        self.config = config
        self.tenant_id = tenant_id
        self.subject_id = subject_id
        self.collection = collection
        self.pool = pool
        self.workflow_pool = workflow_pool or pool
        self._uses_separate_workflow_pool = workflow_pool is not None and workflow_pool is not pool
        self.policy_service = policy_service
        self._owns_llm_provider = llm_provider is None
        self.llm_provider = llm_provider or self._create_llm_provider(llm_provider_factory)
        self.retrieval_service_factory = (
            retrieval_service_factory or retrieval_service.CanonicalRetrievalService
        )
        self.binding = _execution_binding(
            config=self.config,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            collection=self.collection,
        )
        self._active_state: WorkflowJobState | None = None

    async def run_iteration(
        self,
        state: WorkflowJobState,
        *,
        iteration_index: int,
    ) -> Mapping[str, Any]:
        """Execute or reconcile one durable loop iteration."""

        self._validate_state_scope(state)
        self._active_state = state
        try:
            prior_results = _iteration_results_from_state(state)
            if len(prior_results) >= iteration_index:
                return {
                    "iteration": iteration_index,
                    "resumed_from_checkpoint": True,
                    "result": prior_results[iteration_index - 1],
                }
            pending_review = _pending_human_review(state, iteration_index=iteration_index)
            if pending_review is not None:
                return await self._resume_human_reviewed_iteration(state, pending_review)
            return await self._run_uncached_iteration(state, iteration_index=iteration_index)
        finally:
            self._active_state = None
            await self._close_owned_llm_provider()

    async def _run_uncached_iteration(
        self, state: WorkflowJobState, *, iteration_index: int
    ) -> Mapping[str, Any]:
        queue_items = _queue_from_state(state)
        queue = InMemoryOrchestrationQueue(queue_items)
        loop = AutonomousOrchestrationLoop(
            queue=queue,
            planner=self._plan,
            fetcher=self._fetch,
            extractor=self._extract,
            writer=self._write,
            on_iteration_result=lambda result, snapshot, status: self._persist_iteration(
                state, result, snapshot=snapshot, status=status
            ),
        )
        result = await loop.run(max_iterations=1)
        if not result.results:
            await self._persist_final_loop_status(state, queue=queue, status=result.status)
            return {
                "iteration": iteration_index,
                "idle": True,
                "status": result.status.to_dict(),
            }
        item = result.results[0]
        if not item.success:
            raise RuntimeError(item.error or "orchestration iteration failed")
        await self._persist_final_loop_status(state, queue=queue, status=result.status)
        return {
            "iteration": iteration_index,
            "result": item.to_dict(),
            "status": result.status.to_dict(),
        }

    async def _plan(self, item: OrchestrationWorkItem) -> OrchestrationPlan:
        budget = RuntimeBudget.from_config(self.config)
        prompt = (
            "Create a compact JSON plan for this tenant-scoped RAG investigation. "
            "Return JSON with keys objective and steps. Keep steps actionable and bounded.\n\n"
            f"Objective: {item.objective}\nTenant: {self.tenant_id}\nCollection: {self.collection}"
        )
        active_job_id = self._active_state.job_id if self._active_state is not None else ""
        schema = _planner_json_schema(max_steps=max(1, min(6, budget.max_agent_steps)))
        schema_enforced = _provider_accepts_json_schema_usage(self.llm_provider)
        provider_name, model_id = _llm_provider_identity(self.llm_provider, self.config)
        raw = await self._generate(
            prompt,
            context=("orchestration_planner", self.collection, active_job_id),
            json_schema=schema,
            max_output_tokens=512,
        )
        parsed = (
            _parse_structured_json_object(raw, schema, component="planner")
            if schema_enforced
            else _parse_legacy_json_object(raw, component="planner")
        )
        steps = parsed.get("steps")
        if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
            raise RuntimeError("orchestration planner JSON must include steps array")
        step_values = tuple(_coerce_plan_step(step) for step in steps)
        step_values = tuple(step for step in step_values if step)
        if not step_values:
            raise RuntimeError("orchestration planner returned no executable steps")
        return OrchestrationPlan(
            objective=_optional_plan_objective(parsed.get("objective"), default=item.objective),
            steps=step_values[: max(1, min(6, budget.max_agent_steps))],
            metadata={
                "planner": "llm",
                "model": model_id,
                "provider": provider_name,
                "raw": raw[:2000],
                "binding": self.binding,
            },
        )

    async def _fetch(
        self, item: OrchestrationWorkItem, plan: OrchestrationPlan
    ) -> Mapping[str, Any]:
        del plan
        service = cast(
            Any,
            self.retrieval_service_factory(
                config=self.config,
                pool=self.pool,
                policy_service=self.policy_service,
            ),
        )
        try:
            budget = RuntimeBudget.from_config(self.config)
            request = retrieval_service.RetrievalServiceRequest(
                query=item.objective,
                tenant_id=self.tenant_id,
                collection=self.collection,
                top_k=budget.max_candidates_per_route,
                subject=SubjectContext(
                    subject_id=self.subject_id,
                    allowed_tenant_ids=(self.tenant_id,),
                ),
                explain=True,
            )
            timeout_seconds = await self._charge_api_budget_before_call(
                context=("orchestration_retrieval", self.collection, item.item_id),
                budget=budget,
            )
            started = time.perf_counter()
            try:
                result = await asyncio.wait_for(service.retrieve(request), timeout=timeout_seconds)
            except Exception:
                await self._record_api_latency_after_call(
                    elapsed_ms=(time.perf_counter() - started) * 1000, budget=budget
                )
                raise
            await self._record_api_latency_after_call(
                elapsed_ms=(time.perf_counter() - started) * 1000, budget=budget
            )
            return {
                "query": result.query,
                "tenant_id": self.tenant_id,
                "collection": self.collection,
                "results": [_search_result_payload(candidate) for candidate in result.results],
                "metadata": dict(result.metadata),
            }
        finally:
            close = getattr(service, "close", None)
            if close is not None:
                value = close()
                if inspect.isawaitable(value):
                    await value

    async def _extract(
        self,
        item: OrchestrationWorkItem,
        plan: OrchestrationPlan,
        fetched: Any,
    ) -> Mapping[str, Any]:
        budget = RuntimeBudget.from_config(self.config)
        evidence_records = _evidence_records(fetched)
        evidence = _evidence_text(evidence_records)
        evidence_ids = ", ".join(record["evidence_id"] for record in evidence_records)
        prompt = (
            "Extract candidate facts from the evidence for review. Return strict JSON with "
            "answer, claims, and follow_ups. Each claim must include subject, predicate, "
            "object_value, confidence, and evidence_ids. evidence_ids must be a subset of "
            "the listed IDs. Do not promote facts.\n\n"
            f"Objective: {item.objective}\nPlan: {', '.join(plan.steps)}\n"
            f"Allowed evidence_ids: {evidence_ids}\nEvidence:\n{evidence}"
        )
        schema = _extractor_json_schema(
            allowed_evidence_ids=[str(record["evidence_id"]) for record in evidence_records],
            max_claims=budget.max_total_candidates,
            max_follow_ups=budget.max_agent_steps,
        )
        schema_enforced = _provider_accepts_json_schema_usage(self.llm_provider)
        raw = await self._generate(
            prompt,
            context=("orchestration_extractor", self.collection, item.item_id),
            json_schema=schema,
            max_output_tokens=1024,
        )
        parsed = (
            _parse_structured_json_object(raw, schema, component="extractor")
            if schema_enforced
            else _parse_legacy_json_object(raw, component="extractor")
        )
        normalized = _normalize_extracted(
            parsed,
            item=item,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            collection=self.collection,
            evidence_records=evidence_records,
            raw=raw,
            provider_identity=_llm_provider_identity(self.llm_provider, self.config),
        )
        return cast(Mapping[str, Any], _json_safe(normalized))

    async def _write(
        self,
        item: OrchestrationWorkItem,
        plan: OrchestrationPlan,
        extracted: Any,
    ) -> OrchestrationWriteResult:
        record_id = str(uuid5(NAMESPACE_URL, f"{self.tenant_id}:{item.item_id}:candidate"))
        candidates = _candidate_fact_rows(
            item,
            extracted,
            record_id=record_id,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            collection=self.collection,
            provider_identity=_llm_provider_identity(self.llm_provider, self.config),
        )
        return OrchestrationWriteResult(
            success=True,
            record_id=record_id,
            metadata={
                "sink": "rag_workflow_jobs",
                "candidate_fact_ids": [candidate["fact_id"] for candidate in candidates],
                "candidate_facts": candidates,
                "autopromoted": False,
                "plan": plan.to_dict(),
                "human_review_required": _human_review_required(self._active_state),
            },
        )

    async def _persist_iteration(
        self,
        state: WorkflowJobState,
        result: OrchestrationIterationResult,
        *,
        snapshot: Sequence[OrchestrationWorkItem],
        status: Any,
    ) -> None:
        if not result.success:
            return
        metadata = dict(state.metadata)
        results = _iteration_results_from_state(state)
        results.append(result.to_dict())
        metadata["orchestration_results"] = results
        metadata["orchestration_queue"] = [item.to_dict() for item in snapshot]
        metadata["orchestration_status"] = status.to_dict()
        await self._persist_iteration_and_candidates(state, result, metadata=metadata)
        state.metadata = metadata

    async def _persist_final_loop_status(
        self,
        state: WorkflowJobState,
        *,
        queue: InMemoryOrchestrationQueue,
        status: Any,
    ) -> None:
        metadata = dict(state.metadata)
        metadata["orchestration_queue"] = [item.to_dict() for item in queue.snapshot()]
        metadata["orchestration_status"] = status.to_dict()
        state.metadata = metadata
        await _save_state_if_possible(state, self.workflow_pool)

    async def _persist_iteration_and_candidates(
        self,
        state: WorkflowJobState,
        result: OrchestrationIterationResult,
        *,
        metadata: Mapping[str, Any],
    ) -> None:
        write_metadata = (
            dict(result.write_result.metadata)
            if result.write_result is not None and isinstance(result.write_result.metadata, Mapping)
            else {}
        )
        candidate_rows = _candidate_rows_from_write_metadata(write_metadata)
        if bool(write_metadata.get("human_review_required")):
            await self._request_human_review_for_iteration(
                state,
                result,
                candidate_rows=candidate_rows,
                checkpoint_metadata=metadata,
            )
        if self._uses_separate_workflow_pool:
            async with self.pool.acquire() as conn:
                async with _tenant_transaction(conn, state.tenant_id):
                    for row in candidate_rows:
                        await _insert_candidate_fact(conn, row)
            async with self.workflow_pool.acquire() as conn:
                async with _tenant_transaction(conn, state.tenant_id):
                    await _checkpoint_state(conn, state, metadata=metadata)
            return
        async with self.pool.acquire() as conn:
            async with _tenant_transaction(conn, state.tenant_id):
                for row in candidate_rows:
                    await _insert_candidate_fact(conn, row)
                await _checkpoint_state(conn, state, metadata=metadata)

    async def _request_human_review_for_iteration(
        self,
        state: WorkflowJobState,
        result: OrchestrationIterationResult,
        *,
        candidate_rows: Sequence[Mapping[str, Any]],
        checkpoint_metadata: Mapping[str, Any],
    ) -> None:
        step = state.active_step or "loop_iteration"
        action = _human_review_action(candidate_rows, checkpoint_metadata=checkpoint_metadata)
        evidence = _human_review_evidence(result)
        config = _human_review_config(self.config, self.binding, self.collection)
        review_metadata = dict(state.metadata)
        review_metadata["orchestration_pending_human_review"] = {
            "iteration": len(_iteration_results_from_state(state)) + 1,
            "step": step,
            "result": result.to_dict(),
            "action": action,
            "evidence": evidence,
            "config": config,
        }
        state.metadata = review_metadata
        await require_human_review(
            state=state,
            step=step,
            subject_id=self.subject_id,
            action=action,
            evidence=evidence,
            config=config,
            review_store=HumanReviewStore(self.workflow_pool),
            idempotency_key=f"{state.job_id}:{step}:candidate-write",
            metadata={"integration": "autonomous_orchestration_loop"},
        )

    async def _resume_human_reviewed_iteration(
        self, state: WorkflowJobState, pending_review: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        step = str(pending_review.get("step") or state.active_step or "loop_iteration")
        action = cast(Mapping[str, Any], pending_review.get("action") or {})
        evidence = cast(Mapping[str, Any], pending_review.get("evidence") or {})
        config = cast(Mapping[str, Any], pending_review.get("config") or {})
        result_payload = dict(cast(Mapping[str, Any], pending_review.get("result") or {}))
        checkpoint_metadata = dict(cast(Mapping[str, Any], action.get("checkpoint_metadata") or {}))
        if not checkpoint_metadata:
            checkpoint_metadata = dict(state.metadata)
        candidate_rows = [
            dict(row) for row in action.get("candidate_facts", []) if isinstance(row, Mapping)
        ]

        async def write_candidates(conn: Any, _approved: dict[str, Any]) -> Mapping[str, Any]:
            for row in candidate_rows:
                await _insert_candidate_fact(conn, row)
            return {
                "candidate_fact_ids": [str(row.get("fact_id")) for row in candidate_rows],
                "result": result_payload,
            }

        review_store = HumanReviewStore(self.workflow_pool)
        await review_store.propose(
            state,
            step=step,
            subject_id=self.subject_id,
            action=action,
            evidence=evidence,
            config=config,
            idempotency_key=f"{state.job_id}:{step}:candidate-write",
            metadata={"integration": "autonomous_orchestration_loop"},
        )
        if self._uses_separate_workflow_pool:
            approved_action = await approved_human_review_action(
                state=state,
                step=step,
                action=action,
                evidence=evidence,
                config=config,
                review_store=review_store,
            )
            async with self.pool.acquire() as conn:
                async with _tenant_transaction(conn, state.tenant_id):
                    await write_candidates(conn, approved_action)

            async def mark_applied(_conn: Any, approved: dict[str, Any]) -> Mapping[str, Any]:
                return {
                    "candidate_fact_ids": [
                        str(row.get("fact_id"))
                        for row in approved.get("candidate_facts", [])
                        if isinstance(row, Mapping)
                    ],
                    "result": result_payload,
                    "content_write": "idempotent",
                }

            await review_store.apply_approved_sql_effect(
                state,
                step=step,
                action=action,
                evidence=evidence,
                config=config,
                effect=mark_applied,
                checkpoint_metadata=checkpoint_metadata,
            )
        else:
            await review_store.apply_approved_sql_effect(
                state,
                step=step,
                action=action,
                evidence=evidence,
                config=config,
                effect=write_candidates,
                checkpoint_metadata=checkpoint_metadata,
            )
        return {
            "iteration": int(pending_review.get("iteration") or 1),
            "resumed_from_human_review": True,
            "result": result_payload,
        }

    async def _generate(
        self,
        prompt: str,
        *,
        context: Sequence[str],
        json_schema: Mapping[str, object] | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        if json_schema is not None:
            json_schema = _prepare_json_schema_for_generation(self.llm_provider, json_schema)
        state = self._active_state
        budget = RuntimeBudget.from_config(self.config)
        timeout_seconds = budget.provider_timeout_ms / 1000
        invocation_id: str | None = None
        if state is not None:
            invocation_id = _logical_llm_invocation_id(
                state,
                binding=self.binding,
                tenant_id=self.tenant_id,
                subject_id=self.subject_id,
                collection=self.collection,
                context=context,
                prompt=prompt,
            )
            timeout_seconds = await _charge_llm_budget_before_call(
                state,
                self.workflow_pool,
                binding=self.binding,
                tenant_id=self.tenant_id,
                subject_id=self.subject_id,
                collection=self.collection,
                context=context,
                invocation_id=invocation_id,
                budget=budget,
            )
        started = time.perf_counter()
        try:
            raw = _generate_with_optional_invocation_id(
                self.llm_provider,
                prompt,
                tenant_id=self.tenant_id,
                context=context,
                invocation_id=invocation_id,
                json_schema=json_schema,
                max_output_tokens=max_output_tokens,
            )
            value = (
                await asyncio.wait_for(raw, timeout=timeout_seconds)
                if inspect.isawaitable(raw)
                else raw
            )
        except TimeoutError as exc:
            if state is not None:
                await _record_provider_latency_after_call(
                    state,
                    self.workflow_pool,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    budget=budget,
                )
            raise RuntimeError("orchestration LLM provider timed out") from exc
        except Exception:
            if state is not None:
                await _record_provider_latency_after_call(
                    state,
                    self.workflow_pool,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    budget=budget,
                )
            raise
        if state is not None:
            await _record_provider_latency_after_call(
                state,
                self.workflow_pool,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                budget=budget,
            )
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError("orchestration LLM returned an empty response")
        return value.strip()

    async def _charge_api_budget_before_call(
        self, *, context: Sequence[str], budget: RuntimeBudget
    ) -> float:
        state = self._active_state
        if state is None:
            return budget.provider_timeout_ms / 1000
        return await _charge_api_budget_before_call(
            state,
            self.workflow_pool,
            binding=self.binding,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            collection=self.collection,
            context=context,
            budget=budget,
        )

    async def _record_api_latency_after_call(
        self, *, elapsed_ms: float, budget: RuntimeBudget
    ) -> None:
        state = self._active_state
        if state is not None:
            await _record_provider_latency_after_call(
                state, self.workflow_pool, elapsed_ms=elapsed_ms, budget=budget
            )

    async def _close_owned_llm_provider(self) -> None:
        if not self._owns_llm_provider:
            return
        close = getattr(self.llm_provider, "close", None)
        if close is None:
            return
        value = close()
        if inspect.isawaitable(value):
            await value

    def _validate_state_scope(self, state: WorkflowJobState) -> None:
        expected_payload = {
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "collection": self.collection,
        }
        for key, expected in expected_payload.items():
            observed = str(state.payload.get(key) or state.metadata.get(key) or "")
            if observed != expected:
                raise RuntimeError(
                    f"orchestration state scope mismatch for {key}: expected {expected!r}, got {observed!r}"
                )
        existing = state.metadata.get("execution_binding")
        has_resume_artifacts = any(
            key in state.metadata for key in ("orchestration_results", "orchestration_budget")
        )
        attempt_count = sum(
            int(value) for value in state.attempts.values() if isinstance(value, int) and value > 0
        )
        if existing is None and (has_resume_artifacts or attempt_count > 1):
            raise RuntimeError("orchestration state execution binding is required for resume")
        if existing is not None and existing != self.binding:
            raise RuntimeError("orchestration state execution binding mismatch")
        state.metadata.setdefault("execution_binding", self.binding)

    def _create_llm_provider(self, factory: Callable[..., object] | None) -> LLMProviderProtocol:
        active_factory = factory
        if active_factory is None:
            from triple_hybrid_rag.providers import create_llm_provider  # noqa: PLC0415

            active_factory = create_llm_provider
        provider = active_factory(config=self.config, tenant_id=self.tenant_id)
        generate = getattr(provider, "generate", None)
        if provider is None or generate is None or not callable(generate):
            raise RuntimeError(
                "dependency_unavailable: orchestration LLM provider is not configured"
            )
        return cast(LLMProviderProtocol, provider)


def initial_orchestration_queue(
    request: OrchestrationRuntimeRequest,
) -> tuple[OrchestrationWorkItem, ...]:
    """Build stable tenant-scoped work items from request objectives."""

    return tuple(
        OrchestrationWorkItem(
            item_id=str(
                uuid5(
                    NAMESPACE_URL,
                    ":".join(
                        (
                            request.tenant_id,
                            request.subject_id,
                            request.collection,
                            str((request.metadata or {}).get("run_id", "")),
                            str(index),
                            objective,
                        )
                    ),
                )
            ),
            objective=objective,
            tenant_id=request.tenant_id,
            source="api_request",
            metadata={
                "subject_id": request.subject_id,
                "collection": request.collection,
                **dict(request.metadata or {}),
            },
        )
        for index, objective in enumerate(request.objectives, start=1)
    )


def _iteration_results_from_state(state: WorkflowJobState) -> list[dict[str, Any]]:
    value = state.metadata.get("orchestration_results")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [dict(cast(Mapping[str, Any], item)) for item in value if isinstance(item, Mapping)]


def _queue_from_state(state: WorkflowJobState) -> tuple[OrchestrationWorkItem, ...]:
    raw = state.metadata.get("orchestration_queue")
    if raw is None:
        raw = state.payload.get("initial_queue")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return ()
    items: list[OrchestrationWorkItem] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        data = cast(Mapping[str, Any], item)
        items.append(
            OrchestrationWorkItem(
                item_id=str(data.get("item_id") or ""),
                objective=str(data.get("objective") or ""),
                tenant_id=str(data.get("tenant_id") or state.tenant_id),
                source=str(data.get("source") or "workflow"),
                metadata=dict(cast(Mapping[str, Any], data.get("metadata") or {})),
            )
        )
    return tuple(items)


async def _save_state_if_possible(state: WorkflowJobState, pool: Any) -> None:
    """Persist a fenced metadata checkpoint; fail if the job row was not updated."""

    async with pool.acquire() as conn:
        async with _tenant_transaction(conn, state.tenant_id):
            await _checkpoint_state(conn, state)


@asynccontextmanager
async def _tenant_transaction(conn: Any, tenant_id: str) -> AsyncIterator[None]:
    transaction = getattr(conn, "transaction", None)
    if transaction is None:
        yield
        return
    async with transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        yield


def _search_result_payload(candidate: Any) -> dict[str, Any]:
    metadata = dict(getattr(candidate, "metadata", {}) or {})
    return {
        "id": str(getattr(candidate, "id", "") or getattr(candidate, "chunk_id", "")),
        "title": str(getattr(candidate, "title", "") or ""),
        "content": str(getattr(candidate, "content", getattr(candidate, "text", "")) or ""),
        "score": float(getattr(candidate, "score", getattr(candidate, "final_score", 0.0)) or 0.0),
        "document_id": _optional_text(
            getattr(candidate, "document_id", None) or metadata.get("document_id")
        ),
        "chunk_id": _optional_text(
            getattr(candidate, "chunk_id", None) or metadata.get("chunk_id")
        ),
        "occurrence_id": _optional_text(
            getattr(candidate, "occurrence_id", None) or metadata.get("occurrence_id")
        ),
        "citation_id": _optional_text(metadata.get("citation_id") or metadata.get("citation")),
        "metadata": metadata,
    }


def _evidence_records(fetched: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(fetched, Mapping):
        return ()
    results = fetched.get("results")
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        return ()
    records: list[dict[str, Any]] = []
    for index, item in enumerate(results[:8], start=1):
        if not isinstance(item, Mapping):
            continue
        data = dict(cast(Mapping[str, Any], item))
        content = str(data.get("content") or "")
        if not content.strip():
            continue
        fallback_id = (
            data.get("occurrence_id")
            or data.get("citation_id")
            or data.get("chunk_id")
            or data.get("id")
            or index
        )
        evidence_id = str(fallback_id)
        data["evidence_id"] = evidence_id
        data["content"] = content
        records.append(data)
    return tuple(records)


def _evidence_text(records: Sequence[Mapping[str, Any]]) -> str:
    lines = []
    for record in records:
        title = str(record.get("title") or record.get("id") or "source")
        evidence_id = str(record.get("evidence_id") or "")
        document_id = str(record.get("document_id") or "")
        chunk_id = str(record.get("chunk_id") or "")
        occurrence_id = str(record.get("occurrence_id") or "")
        content = str(record.get("content") or "")
        lines.append(
            f"[{evidence_id}] {title} document_id={document_id} "
            f"chunk_id={chunk_id} occurrence_id={occurrence_id}: {content[:1000]}"
        )
    return "\n".join(lines)[:8000]


def _unique_evidence_record_map(
    evidence_records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    allowed: dict[str, dict[str, Any]] = {}
    duplicates: set[str] = set()
    for record in evidence_records:
        evidence_id = str(record.get("evidence_id") or "")
        if not evidence_id:
            continue
        if evidence_id in allowed:
            duplicates.add(evidence_id)
            continue
        allowed[evidence_id] = dict(record)
    if duplicates:
        duplicate_list = sorted(duplicates)
        raise RuntimeError(
            "orchestration extractor evidence_ids must be unique; "
            f"duplicate evidence_ids: {duplicate_list}"
        )
    return allowed


def _normalize_extracted(
    parsed: Mapping[str, Any],
    *,
    item: OrchestrationWorkItem,
    tenant_id: str,
    subject_id: str,
    collection: str,
    evidence_records: Sequence[Mapping[str, Any]],
    raw: str,
    provider_identity: tuple[str, str],
) -> dict[str, Any]:
    provider_name, model_id = provider_identity
    allowed = _unique_evidence_record_map(evidence_records)
    raw_claims = parsed.get("claims")
    if raw_claims is None:
        raw_claims = []
    if isinstance(raw_claims, Mapping):
        raw_claims = [raw_claims]
    if not isinstance(raw_claims, Sequence) or isinstance(raw_claims, (str, bytes)):
        raise RuntimeError("orchestration extractor JSON claims must be an array")
    claims: list[dict[str, Any]] = []
    for index, claim in enumerate(raw_claims, start=1):
        if not isinstance(claim, Mapping):
            raise RuntimeError("orchestration extractor claim must be an object")
        subject = str(claim.get("subject") or item.objective).strip()
        predicate = str(claim.get("predicate") or "").strip()
        object_value = str(
            claim.get("object_value") or claim.get("object") or claim.get("claim") or ""
        ).strip()
        if not subject or not predicate or not object_value:
            raise RuntimeError(f"orchestration extractor claim {index} is incomplete")
        confidence = _finite_confidence(claim.get("confidence"))
        evidence_ids = _claim_evidence_ids(claim.get("evidence_ids") or claim.get("evidence_id"))
        if not evidence_ids:
            raise RuntimeError(f"orchestration extractor claim {index} has no evidence_ids")
        unknown = [evidence_id for evidence_id in evidence_ids if evidence_id not in allowed]
        if unknown:
            raise RuntimeError(
                f"orchestration extractor claim {index} references unknown evidence_ids: {unknown}"
            )
        bound_records = [allowed[evidence_id] for evidence_id in evidence_ids]
        first = bound_records[0]
        claims.append(
            {
                "subject": subject,
                "predicate": predicate,
                "object_value": object_value,
                "confidence": confidence,
                "evidence_ids": evidence_ids,
                "evidence": [
                    {
                        "evidence_id": str(record.get("evidence_id") or ""),
                        "document_id": _optional_text(record.get("document_id")),
                        "chunk_id": _optional_text(record.get("chunk_id")),
                        "occurrence_id": _optional_text(record.get("occurrence_id")),
                        "citation_id": _optional_text(record.get("citation_id")),
                        "content": str(record.get("content") or ""),
                    }
                    for record in bound_records
                ],
                "document_id": _optional_text(first.get("document_id")),
                "chunk_id": _optional_text(first.get("chunk_id")),
                "occurrence_id": _optional_text(first.get("occurrence_id")),
                "citation_id": _optional_text(first.get("citation_id")),
            }
        )
    follow_ups = parsed.get("follow_ups") or []
    if not isinstance(follow_ups, Sequence) or isinstance(follow_ups, (str, bytes)):
        follow_ups = []
    return {
        "answer": str(parsed.get("answer") or "").strip(),
        "claims": claims,
        "follow_ups": [str(value).strip() for value in follow_ups if str(value).strip()],
        "objective": item.objective,
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "collection": collection,
        "promotion_status": "candidate_pending",
        "autopromoted": False,
        "metadata": {"raw": raw[:2000], "provider": provider_name, "model_id": model_id},
    }


def _candidate_fact_rows(
    item: OrchestrationWorkItem,
    extracted: Any,
    *,
    record_id: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
    provider_identity: tuple[str, str],
) -> list[dict[str, Any]]:
    provider_name, model_id = provider_identity
    rows: list[dict[str, Any]] = []
    for index, claim in enumerate(_claims_from_extracted(extracted), start=1):
        subject = str(claim.get("subject") or item.objective).strip()
        predicate = str(claim.get("predicate") or "investigates").strip()
        object_value = str(claim.get("object_value") or "").strip()
        if not subject or not predicate or not object_value:
            continue
        fact_id = str(
            uuid5(NAMESPACE_URL, f"{record_id}:{index}:{subject}:{predicate}:{object_value}")
        )
        metadata = {
            "source": "autonomous_orchestration_loop",
            "item_id": item.item_id,
            "collection": collection,
            "subject_id": subject_id,
            "evidence": claim.get("evidence"),
            "evidence_ids": list(claim.get("evidence_ids") or []),
            "citation_id": _optional_text(claim.get("citation_id")),
            "workflow_record_id": record_id,
            "promotion_status": "candidate_pending",
            "autopromoted": False,
        }
        rows.append(
            {
                "fact_id": fact_id,
                "tenant_id": tenant_id,
                "document_id": _optional_text(claim.get("document_id")),
                "chunk_id": _optional_text(claim.get("chunk_id")),
                "occurrence_id": _optional_text(claim.get("occurrence_id")),
                "subject": subject,
                "predicate": predicate,
                "object_value": object_value,
                "confidence": _finite_confidence(claim.get("confidence")),
                "model_id": model_id,
                "provider": provider_name,
                "owner_id": subject_id,
                "fact_text": f"{subject} {predicate} {object_value}",
                "evidence_ids": list(claim.get("evidence_ids") or []),
                "metadata": metadata,
            }
        )
    return rows


def _llm_provider_identity(provider: object, config: RAGConfig) -> tuple[str, str]:
    provider_name = _first_text(
        getattr(provider, "provider_name", None),
        _capability_provider_name(provider),
        getattr(config, "rag_llm_provider", None),
    )
    model_id = _first_text(
        getattr(provider, "model_id", None),
        getattr(provider, "model", None),
        _inner_provider_model(provider),
        _configured_llm_model(config, provider_name),
    )
    return provider_name, model_id


def _capability_provider_name(provider: object) -> str:
    capabilities = getattr(provider, "capabilities", None)
    return _optional_text(getattr(capabilities, "provider_name", None))


def _inner_provider_model(provider: object) -> str:
    inner = getattr(provider, "provider", None)
    if inner is None or inner is provider:
        return ""
    return _first_text(getattr(inner, "model_id", None), getattr(inner, "model", None))


def _configured_llm_model(config: RAGConfig, provider_name: str) -> str:
    normalized_provider = provider_name.strip().lower().replace("_", "-")
    if normalized_provider == "ollama":
        return _optional_text(getattr(config, "rag_ollama_model", None))
    if normalized_provider == "local-vrag":
        return _optional_text(getattr(config, "local_vrag_llm_model", None))
    if normalized_provider in {"openai", "openai-compatible"}:
        return _optional_text(getattr(config, "openai_model", None))
    return ""


def _first_text(*values: Any) -> str:
    for value in values:
        text = _optional_text(value)
        if text:
            return text
    return ""


def _human_review_required(state: WorkflowJobState | None) -> bool:
    if state is None:
        return False
    request_metadata = state.metadata.get("request_metadata")
    return bool(state.metadata.get("require_human_review")) or (
        isinstance(request_metadata, Mapping) and bool(request_metadata.get("require_human_review"))
    )


def _candidate_rows_from_write_metadata(write_metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(row) for row in write_metadata.get("candidate_facts", []) if isinstance(row, Mapping)
    ]


def _human_review_action(
    candidate_rows: Sequence[Mapping[str, Any]], *, checkpoint_metadata: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "kind": "persist_candidate_facts",
        "candidate_facts": [_json_safe(dict(row)) for row in candidate_rows],
        "checkpoint_metadata": _json_safe(dict(checkpoint_metadata)),
    }


def _human_review_evidence(result: OrchestrationIterationResult) -> dict[str, Any]:
    fetched = result.fetched if isinstance(result.fetched, Mapping) else {}
    extracted = result.extracted if isinstance(result.extracted, Mapping) else {}
    return {
        "item": result.item.to_dict(),
        "retrieval_results": list(fetched.get("results", []))
        if isinstance(fetched, Mapping)
        else [],
        "claims": list(extracted.get("claims", [])) if isinstance(extracted, Mapping) else [],
    }


def _human_review_config(config: RAGConfig, binding: str, collection: str) -> dict[str, Any]:
    return {
        "configuration_fingerprint": configuration_fingerprint(config),
        "execution_binding": binding,
        "collection": collection,
    }


def _pending_human_review(
    state: WorkflowJobState, *, iteration_index: int
) -> Mapping[str, Any] | None:
    raw = state.metadata.get("orchestration_pending_human_review")
    if not isinstance(raw, Mapping):
        return None
    try:
        pending_iteration = int(raw.get("iteration") or 0)
    except (TypeError, ValueError):
        return None
    return raw if pending_iteration == iteration_index else None


async def _insert_candidate_fact(conn: Any, row: Mapping[str, Any]) -> None:
    row = await _resolve_candidate_fact_references(conn, row)
    evidence_links = await _candidate_evidence_links(conn, row)
    persisted_links = await upsert_evidence_links_on_connection(conn, evidence_links)
    row["metadata"] = dict(row.get("metadata") or {}) | {
        "evidence_links": [evidence.to_dict() for evidence in persisted_links]
    }
    await conn.execute(
        """
        INSERT INTO rag_candidate_facts (
            fact_id, tenant_id, document_id, chunk_id, occurrence_id,
            subject, predicate, object_value, confidence, extractor_id,
            model_id, provider, canonical_subject, canonical_predicate,
            canonical_object, status, review_required, owner_id, fact_text,
            evidence_ids, metadata
        )
        VALUES (
            $1::uuid, $2, NULLIF($3, '')::uuid, NULLIF($4, '')::uuid,
            NULLIF($5, '')::uuid, $6, $7, $8, $9,
            'autonomous_orchestration_loop', $10, $11, lower($6), lower($7),
            lower($8), 'candidate_pending', TRUE, $12, $13, $14::text[], $15::jsonb
        )
        ON CONFLICT (tenant_id, fact_id) DO NOTHING
        """,
        row["fact_id"],
        row["tenant_id"],
        row.get("document_id") or "",
        row.get("chunk_id") or "",
        row.get("occurrence_id") or "",
        row["subject"],
        row["predicate"],
        row["object_value"],
        row["confidence"],
        row.get("model_id") or "",
        row.get("provider") or "",
        row.get("owner_id") or "",
        row.get("fact_text") or "",
        list(row.get("evidence_ids") or []),
        json.dumps(_json_safe(row.get("metadata") or {}), sort_keys=True),
    )


async def _candidate_evidence_links(conn: Any, row: Mapping[str, Any]) -> list[EvidenceLink]:
    metadata = dict(row.get("metadata") or {})
    records = metadata.get("evidence")
    if not isinstance(records, list) or not all(isinstance(record, Mapping) for record in records):
        raise RuntimeError("orchestration candidate fact requires source evidence records")
    allowed = _unique_evidence_record_map(records)
    evidence_ids = _claim_evidence_ids(row.get("evidence_ids"))
    if not evidence_ids or set(evidence_ids) != set(allowed):
        raise RuntimeError("orchestration candidate fact evidence_ids must match source records")
    links = []
    tenant_id = str(row["tenant_id"])
    for evidence_id in evidence_ids:
        record = await _resolve_candidate_fact_references(
            conn, allowed[evidence_id] | {"tenant_id": tenant_id}
        )
        document_id = _optional_text(record.get("document_id"))
        chunk_id = _optional_text(record.get("chunk_id"))
        content = str(record.get("content") or "")
        if not document_id or not chunk_id or not content.strip():
            raise RuntimeError(
                "orchestration candidate evidence requires a source document and chunk"
            )
        occurrence_id = _optional_text(record.get("occurrence_id"))
        links.append(
            EvidenceLink(
                evidence_id=evidence_id,
                tenant_id=tenant_id,
                owner_type=ArtifactKind.CHUNK,
                owner_id=occurrence_id or chunk_id,
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
                span_offsets=SpanOffsets(),
                weight=1.0,
                extractor_id="autonomous_orchestration_loop",
                model_id="",
                provider="",
                provider_version="",
                citation_label=str(record.get("citation_id") or ""),
                metadata=dict(record.get("metadata") or {}) | {"evidence_text": content},
            )
        )
    return links


async def _resolve_candidate_fact_references(conn: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    resolved = dict(row)
    metadata = dict(resolved.get("metadata") or {})
    tenant_id = str(resolved.get("tenant_id") or "")
    occurrence_id = _optional_text(resolved.get("occurrence_id"))
    chunk_id = _optional_text(resolved.get("chunk_id"))
    if occurrence_id:
        occurrence = await conn.fetchrow(
            """
            SELECT document_id, parent_id, chunk_id
            FROM rag_chunk_occurrences
            WHERE tenant_id = $1 AND id = $2::uuid
            """,
            tenant_id,
            occurrence_id,
        )
        if occurrence is None:
            raise RuntimeError(
                "orchestration candidate fact occurrence_id is not present for tenant"
            )
        canonical_chunk_id = _optional_text(occurrence.get("chunk_id"))
        if not canonical_chunk_id:
            raise RuntimeError("orchestration candidate fact occurrence has no child chunk binding")
        if chunk_id and chunk_id != canonical_chunk_id:
            metadata["retrieval_chunk_id"] = chunk_id
        document_id = _optional_text(resolved.get("document_id"))
        canonical_document_id = _optional_text(occurrence.get("document_id"))
        if document_id and canonical_document_id and document_id != canonical_document_id:
            metadata["retrieval_document_id"] = document_id
        resolved["chunk_id"] = canonical_chunk_id
        if canonical_document_id:
            resolved["document_id"] = canonical_document_id
        resolved["metadata"] = metadata
        return resolved
    if chunk_id:
        child = await conn.fetchrow(
            """
            SELECT document_id
            FROM rag_child_chunks
            WHERE tenant_id = $1 AND id = $2::uuid
            """,
            tenant_id,
            chunk_id,
        )
        if child is None:
            raise RuntimeError(
                "orchestration candidate fact chunk_id is not a child chunk for tenant"
            )
        canonical_document_id = _optional_text(child.get("document_id"))
        if canonical_document_id:
            resolved["document_id"] = canonical_document_id
    return resolved


async def _checkpoint_state(
    conn: Any, state: WorkflowJobState, *, metadata: Mapping[str, Any] | None = None
) -> None:
    row = None
    fetchrow = getattr(conn, "fetchrow", None)
    if fetchrow is not None:
        row = await fetchrow(
            """
            UPDATE rag_workflow_jobs
            SET metadata = $3::jsonb,
                updated_at = CURRENT_TIMESTAMP,
                checkpoint_version = checkpoint_version + 1
            WHERE tenant_id = $1
              AND job_id = $2
              AND status != 'cancelled'
              AND ($4::text IS NULL OR lease_owner = $4::text)
              AND checkpoint_version = $5
            RETURNING checkpoint_version
            """,
            state.tenant_id,
            state.job_id,
            json.dumps(
                _json_safe(metadata if metadata is not None else state.metadata), sort_keys=True
            ),
            state.lease_owner,
            state.checkpoint_version,
        )
    else:
        status = await conn.execute(
            """
            UPDATE rag_workflow_jobs
            SET metadata = $3::jsonb,
                updated_at = CURRENT_TIMESTAMP,
                checkpoint_version = checkpoint_version + 1
            WHERE tenant_id = $1
              AND job_id = $2
              AND status != 'cancelled'
            """,
            state.tenant_id,
            state.job_id,
            json.dumps(
                _json_safe(metadata if metadata is not None else state.metadata), sort_keys=True
            ),
        )
        row = (
            {"checkpoint_version": state.checkpoint_version + 1}
            if str(status).endswith("1") or status == "OK"
            else None
        )
    if row is None:
        raise RuntimeError("orchestration checkpoint failed; workflow lease or active row was lost")
    try:
        state.checkpoint_version = int(row["checkpoint_version"])
    except (KeyError, TypeError, ValueError):
        state.checkpoint_version += 1


async def _charge_llm_budget_before_call(
    state: WorkflowJobState,
    pool: Any,
    *,
    binding: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
    context: Sequence[str],
    invocation_id: str | None,
    budget: RuntimeBudget,
) -> float:
    usage = _budget_usage(
        state,
        binding=binding,
        tenant_id=tenant_id,
        subject_id=subject_id,
        collection=collection,
        budget=budget,
    )
    if usage["llm_calls"] >= budget.max_llm_calls:
        usage["budget_exhausted"] = True
        reasons = usage.setdefault("exhaustion_reasons", [])
        if "llm_call_budget_exhausted" not in reasons:
            reasons.append("llm_call_budget_exhausted")
        state.metadata["orchestration_budget"] = usage
        await _save_state_if_possible(state, pool)
        raise RuntimeError("orchestration LLM call budget exhausted")
    elapsed_ms = _elapsed_ms(usage)
    if elapsed_ms > budget.max_latency_ms:
        usage["budget_exhausted"] = True
        reasons = usage.setdefault("exhaustion_reasons", [])
        if "latency_budget_exhausted" not in reasons:
            reasons.append("latency_budget_exhausted")
        state.metadata["orchestration_budget"] = usage
        await _save_state_if_possible(state, pool)
        raise RuntimeError("orchestration elapsed budget exhausted")
    usage["llm_calls"] += 1
    usage["api_calls"] += 1
    usage.setdefault("call_contexts", []).append(list(context[:3]))
    _mark_active_budget_operation(usage, kind="llm", context=context, invocation_id=invocation_id)
    state.metadata["orchestration_budget"] = usage
    await _save_state_if_possible(state, pool)
    return _remaining_timeout_seconds(usage, budget)


async def _charge_api_budget_before_call(
    state: WorkflowJobState,
    pool: Any,
    *,
    binding: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
    context: Sequence[str],
    budget: RuntimeBudget,
) -> float:
    usage = _budget_usage(
        state,
        binding=binding,
        tenant_id=tenant_id,
        subject_id=subject_id,
        collection=collection,
        budget=budget,
    )
    if usage["api_calls"] >= budget.max_api_calls:
        usage["budget_exhausted"] = True
        reasons = usage.setdefault("exhaustion_reasons", [])
        if "api_call_budget_exhausted" not in reasons:
            reasons.append("api_call_budget_exhausted")
        state.metadata["orchestration_budget"] = usage
        await _save_state_if_possible(state, pool)
        raise RuntimeError("orchestration provider API call budget exhausted")
    elapsed_ms = _elapsed_ms(usage)
    if elapsed_ms >= budget.max_latency_ms:
        usage["budget_exhausted"] = True
        reasons = usage.setdefault("exhaustion_reasons", [])
        if "latency_budget_exhausted" not in reasons:
            reasons.append("latency_budget_exhausted")
        state.metadata["orchestration_budget"] = usage
        await _save_state_if_possible(state, pool)
        raise RuntimeError("orchestration elapsed budget exhausted")
    usage["api_calls"] += 1
    usage.setdefault("call_contexts", []).append(list(context[:3]))
    _mark_active_budget_operation(usage, kind="api", context=context)
    state.metadata["orchestration_budget"] = usage
    await _save_state_if_possible(state, pool)
    return _remaining_timeout_seconds(usage, budget)


async def _record_provider_latency_after_call(
    state: WorkflowJobState, pool: Any, *, elapsed_ms: float, budget: RuntimeBudget
) -> None:
    usage = state.metadata.get("orchestration_budget")
    if not isinstance(usage, Mapping):
        return
    mutable = dict(usage)
    mutable["latency_ms"] = float(mutable.get("latency_ms") or 0.0) + max(0.0, elapsed_ms)
    mutable.pop("active_operation", None)
    if mutable["latency_ms"] > budget.max_latency_ms:
        mutable["budget_exhausted"] = True
        reasons = mutable.setdefault("exhaustion_reasons", [])
        if "latency_budget_exhausted" not in reasons:
            reasons.append("latency_budget_exhausted")
    state.metadata["orchestration_budget"] = mutable
    await _save_state_if_possible(state, pool)


def _budget_usage(
    state: WorkflowJobState,
    *,
    binding: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
    budget: RuntimeBudget,
) -> dict[str, Any]:
    value = state.metadata.get("orchestration_budget")
    if isinstance(value, Mapping):
        usage = dict(value)
    else:
        usage = {}
    observed_binding = usage.get("binding")
    if observed_binding is not None and observed_binding != binding:
        raise RuntimeError("orchestration budget binding mismatch")
    now = time.time()
    usage.setdefault("binding", binding)
    usage.setdefault("tenant_id", tenant_id)
    usage.setdefault("subject_id", subject_id)
    usage.setdefault("collection", collection)
    usage.setdefault("started_epoch", now)
    usage.setdefault("llm_calls", 0)
    usage.setdefault("api_calls", 0)
    usage.setdefault("latency_ms", 0.0)
    usage.setdefault("budget_exhausted", False)
    usage.setdefault("exhaustion_reasons", [])
    usage["budget"] = budget.to_dict()
    _charge_interrupted_active_operation(usage)
    for key, expected in {
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "collection": collection,
    }.items():
        if str(usage.get(key) or "") != expected:
            raise RuntimeError(f"orchestration budget scope mismatch for {key}")
    return usage


def _charge_interrupted_active_operation(usage: dict[str, Any]) -> None:
    active = usage.get("active_operation")
    if not isinstance(active, Mapping):
        return
    try:
        usage["latency_ms"] = interrupted_elapsed_ms(
            active.get("started_at"), active.get("started_elapsed_ms")
        )
    except ValueError as exc:
        raise RuntimeError("orchestration active budget checkpoint is malformed") from exc
    usage.pop("active_operation", None)


def _mark_active_budget_operation(
    usage: dict[str, Any],
    *,
    kind: str,
    context: Sequence[str],
    invocation_id: str | None = None,
) -> None:
    active_operation: dict[str, Any] = {
        "kind": kind,
        "context": list(context[:3]),
        "started_at": datetime.now(UTC).isoformat(),
        "started_elapsed_ms": int(float(usage.get("latency_ms") or 0.0)),
    }
    if invocation_id:
        active_operation["invocation_id"] = invocation_id
    usage["active_operation"] = active_operation


def _logical_llm_invocation_id(
    state: WorkflowJobState,
    *,
    binding: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
    context: Sequence[str],
    prompt: str,
) -> str:
    payload = {
        "kind": "orchestration_llm",
        "binding": binding,
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "collection": collection,
        "job_id": state.job_id,
        "active_step": state.active_step,
        "workflow_name": state.workflow_name,
        "context": list(context),
        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"orchestration-llm:{digest}"


def _generate_with_optional_invocation_id(
    provider: LLMProviderProtocol,
    prompt: str,
    *,
    tenant_id: str,
    context: Sequence[str],
    invocation_id: str | None,
    json_schema: Mapping[str, object] | None = None,
    max_output_tokens: int | None = None,
) -> str | Awaitable[str]:
    if json_schema is not None:
        normalized_schema = dict(json_schema)
        usage_method = getattr(provider, "generate_with_usage", None)
        if usage_method is not None and callable(usage_method):
            if not _callable_accepts_kwarg(usage_method, "json_schema"):
                raise RuntimeError(
                    "structured_output_unavailable: orchestration provider generate_with_usage "
                    "does not accept json_schema"
                )
            kwargs: dict[str, object] = {
                "tenant_id": tenant_id,
                "context": context,
                "max_output_tokens": max_output_tokens or 1024,
                "json_schema": normalized_schema,
            }
            if invocation_id and _callable_accepts_kwarg(usage_method, "invocation_id"):
                kwargs["invocation_id"] = invocation_id
            return _generate_with_usage_text(usage_method, prompt, kwargs, normalized_schema)
    if invocation_id and _provider_accepts_invocation_id(provider):
        return provider.generate(
            prompt,
            tenant_id=tenant_id,
            context=context,
            invocation_id=invocation_id,  # type: ignore[call-arg]
        )
    return provider.generate(prompt, tenant_id=tenant_id, context=context)


def _prepare_json_schema_for_generation(
    provider: object, json_schema: Mapping[str, object]
) -> dict[str, Any]:
    normalized_schema = validate_json_schema(json_schema)
    usage_method = getattr(provider, "generate_with_usage", None)
    if (
        usage_method is not None
        and callable(usage_method)
        and not _callable_accepts_kwarg(usage_method, "json_schema")
    ):
        raise RuntimeError(
            "structured_output_unavailable: orchestration provider generate_with_usage "
            "does not accept json_schema"
        )
    return normalized_schema


async def _generate_with_usage_text(
    usage_method: Callable[..., Any],
    prompt: str,
    kwargs: Mapping[str, object],
    json_schema: Mapping[str, Any],
) -> str:
    result = usage_method(prompt, **dict(kwargs))
    if inspect.isawaitable(result):
        result = await result
    text = getattr(result, "text", None)
    if not isinstance(text, str):
        raise RuntimeError("orchestration generate_with_usage must return text")
    validate_json_schema_output(text, json_schema)
    return text


def _callable_accepts_kwarg(callable_obj: Callable[..., Any], name: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False
    return name in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _provider_accepts_json_schema_usage(provider: object) -> bool:
    usage_method = getattr(provider, "generate_with_usage", None)
    return callable(usage_method) and _callable_accepts_kwarg(usage_method, "json_schema")


def _provider_accepts_invocation_id(provider: object) -> bool:
    if bool(getattr(provider, "__supports_budget_invocations__", False)):
        return True
    generate = getattr(provider, "generate", None)
    if generate is None or not callable(generate):
        return False
    try:
        signature = inspect.signature(generate)
    except (TypeError, ValueError):
        return False
    return "invocation_id" in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _elapsed_ms(usage: Mapping[str, Any]) -> float:
    try:
        started = float(usage.get("started_epoch") or time.time())
        wall_ms = max(0.0, (time.time() - started) * 1000)
    except (TypeError, ValueError):
        wall_ms = 0.0
    try:
        recorded_ms = max(0.0, float(usage.get("latency_ms") or 0.0))
    except (TypeError, ValueError):
        recorded_ms = 0.0
    return max(wall_ms, recorded_ms)


def _remaining_timeout_seconds(usage: Mapping[str, Any], budget: RuntimeBudget) -> float:
    remaining_latency_ms = budget.max_latency_ms - _elapsed_ms(usage)
    remaining_ms = min(float(budget.provider_timeout_ms), remaining_latency_ms)
    if remaining_ms <= 0:
        raise RuntimeError("orchestration elapsed budget exhausted")
    return remaining_ms / 1000


def _planner_json_schema(*, max_steps: int) -> dict[str, object]:
    max_items = max(1, int(max_steps))
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["objective", "steps"],
        "properties": {
            "objective": {"type": "string", "minLength": 1, "maxLength": 1000},
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_items,
                "items": {"type": "string", "minLength": 1, "maxLength": 500},
            },
        },
    }


def _extractor_json_schema(
    *, allowed_evidence_ids: Sequence[str], max_claims: int, max_follow_ups: int
) -> dict[str, object]:
    evidence_ids = [str(value) for value in allowed_evidence_ids]
    max_claim_items = max(0, int(max_claims))
    evidence_item: dict[str, object] = {"type": "string", "minLength": 1}
    if evidence_ids:
        evidence_item["enum"] = evidence_ids
    claim_schema: dict[str, object] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["subject", "predicate", "object_value", "confidence", "evidence_ids"],
        "properties": {
            "subject": {"type": "string", "minLength": 1, "maxLength": 500},
            "predicate": {"type": "string", "minLength": 1, "maxLength": 200},
            "object_value": {"type": "string", "minLength": 1, "maxLength": 1000},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "evidence_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": max(1, min(len(evidence_ids), 8)),
                "items": evidence_item,
            },
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["answer", "claims", "follow_ups"],
        "properties": {
            "answer": {"type": "string", "maxLength": 4000},
            "claims": {
                "type": "array",
                "minItems": 0,
                "maxItems": max_claim_items,
                "items": claim_schema,
            },
            "follow_ups": {
                "type": "array",
                "minItems": 0,
                "maxItems": max(0, int(max_follow_ups)),
                "items": {"type": "string", "minLength": 1, "maxLength": 500},
            },
        },
    }


def _parse_structured_json_object(
    raw: str, schema: Mapping[str, Any], *, component: str
) -> dict[str, Any]:
    try:
        return validate_json_schema_output(raw, schema)
    except Exception as exc:
        parsed = _parse_json_object(raw)
        if parsed is None:
            raise RuntimeError(f"orchestration {component} returned invalid JSON") from exc
        raise RuntimeError(f"orchestration {component} structured output invalid: {exc}") from exc


def _parse_legacy_json_object(raw: str, *, component: str) -> dict[str, Any]:
    parsed = _parse_json_object(raw)
    if parsed is None:
        raise RuntimeError(f"orchestration {component} returned invalid JSON")
    return parsed


def _coerce_plan_step(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        for field in ("step", "description", "action", "query"):
            candidate = value.get(field)
            if candidate is None:
                continue
            if not isinstance(candidate, str):
                raise RuntimeError(f"orchestration planner step field {field} must be a string")
            return candidate.strip()
        raise RuntimeError(
            "orchestration planner object steps must include one of: step, description, action, query"
        )
    raise RuntimeError("orchestration planner steps must be strings or documented objects")


def _optional_plan_objective(value: Any, *, default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise RuntimeError("orchestration planner objective must be a string")
    stripped = value.strip()
    return stripped or default


def _claim_evidence_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _finite_confidence(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("orchestration extractor confidence must be numeric") from exc
    if not math.isfinite(number):
        raise RuntimeError("orchestration extractor confidence must be finite")
    if number < 0 or number > 1:
        raise RuntimeError("orchestration extractor confidence must be between 0 and 1")
    return number


def _optional_text(value: Any) -> str:
    return "" if value is None else str(value)


def _execution_binding(
    *, config: RAGConfig, tenant_id: str, subject_id: str, collection: str
) -> str:
    payload = {
        "configuration_fingerprint": configuration_fingerprint(config),
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "collection": collection,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _claims_from_extracted(extracted: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(extracted, Mapping):
        return ()
    claims = extracted.get("claims")
    if isinstance(claims, Mapping):
        return (cast(Mapping[str, Any], claims),)
    if isinstance(claims, Sequence) and not isinstance(claims, (str, bytes)):
        return tuple(cast(Mapping[str, Any], item) for item in claims if isinstance(item, Mapping))
    return ()


def _parse_json_object(value: str) -> dict[str, Any] | None:
    stripped = value.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _bounded_float(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number < 0:
        return 0.0
    if number > 1:
        return 1.0
    return number


def _payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


__all__ = [
    "DurableOrchestrationRuntime",
    "LLMCallable",
    "OrchestrationRuntimeRequest",
    "initial_orchestration_queue",
]
