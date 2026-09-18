"""Three-tier ingestion deduplication orchestration.

The orchestrator is intentionally dependency-light:
- Tier 1 uses exact SHA-256 content hashes.
- Tier 2 uses optional datasketch MinHash LSH when available, with a deterministic
  local Jaccard fallback when it is not installed.
- Tier 3 delegates semantic duplicate detection to an injected vector-search seam.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, cast

from triple_hybrid_rag.config import RAGConfig

logger = logging.getLogger(__name__)


DEFAULT_TENANT_ID = "default"
_TOKEN_RE = re.compile(r"[\w']+")


class DedupTier(str, Enum):
    """Deduplication tier that made the ingest decision."""

    DISABLED = "disabled"
    TIER_1_EXACT_HASH = "tier1_exact_hash"
    TIER_2_MINHASH = "tier2_minhash"
    TIER_3_SEMANTIC = "tier3_semantic"
    UNIQUE = "unique"


@dataclass(frozen=True)
class DedupDocument:
    """Document candidate evaluated by the deduplication orchestrator.

    Args:
        document_id: Stable caller-provided candidate document identifier.
        tenant_id: Tenant scope for all duplicate checks.
        text: Normalized document text used for near-duplicate checks.
        content_hash: Optional SHA-256 content hash. If omitted, it is computed
            from ``text``.
        embedding: Optional semantic vector for Tier 3 duplicate lookup.
        metadata: Caller metadata echoed into decisions for audit/debug use.
    """

    document_id: str
    tenant_id: str = DEFAULT_TENANT_ID
    text: str = ""
    content_hash: str | None = None
    embedding: Sequence[float] | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def sha256_content_hash(self) -> str:
        """Return the exact SHA-256 content hash for this candidate."""

        if self.content_hash:
            return _normalize_content_hash(self.content_hash)
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DedupMatch:
    """A matching existing document found by one deduplication tier.

    Args:
        document_id: Existing duplicate document identifier.
        tenant_id: Tenant that owns the existing document.
        tier: Tier that produced the match.
        score: Similarity score in the range 0.0-1.0.
        reason: Deterministic operator-facing match reason.
        metadata: Optional backend-specific match metadata.
    """

    document_id: str
    tenant_id: str
    tier: DedupTier
    score: float
    reason: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DedupDecision:
    """Deterministic ingest/duplicate decision from the unified pipeline.

    Args:
        should_ingest: ``True`` when the caller should continue ingestion.
        tier: Tier that produced the terminal decision.
        document_id: Candidate document identifier.
        tenant_id: Tenant scope used for all checks.
        content_hash: SHA-256 content hash used by Tier 1.
        match: Duplicate match when ``should_ingest`` is false.
        reason: Stable human-readable explanation.
        fallback_used: Whether optional Tier 2 MinHash LSH degraded to local
            fallback behavior.
    """

    should_ingest: bool
    tier: DedupTier
    document_id: str
    tenant_id: str
    content_hash: str
    match: DedupMatch | None
    reason: str
    fallback_used: bool = False


class SemanticDuplicateStore(Protocol):
    """Injected seam for semantic duplicate lookup against pgvector or a fake."""

    async def find_semantic_duplicates(
        self,
        *,
        tenant_id: str,
        embedding: Sequence[float],
        threshold: float,
        limit: int,
    ) -> Sequence[DedupMatch]:
        """Return tenant-scoped semantic matches at or above ``threshold``."""

        ...


@dataclass(frozen=True)
class DedupConfig:
    """Runtime thresholds and toggles for the three-tier pipeline."""

    enabled: bool = True
    tier1_enabled: bool = True
    tier2_enabled: bool = True
    tier3_enabled: bool = False
    tier2_threshold: float = 0.82
    tier3_threshold: float = 0.90
    minhash_num_perm: int = 128
    semantic_limit: int = 5

    @classmethod
    def from_rag_config(cls, config: RAGConfig | None) -> DedupConfig:
        """Create dedup settings from ``RAGConfig`` with safe defaults."""

        if config is None:
            return cls()
        return cls(
            enabled=config.rag_dedup_enabled,
            tier1_enabled=config.rag_dedup_tier1_enabled,
            tier2_enabled=config.rag_dedup_tier2_enabled,
            tier3_enabled=config.rag_dedup_tier3_enabled,
            tier2_threshold=config.rag_dedup_tier2_threshold,
            tier3_threshold=config.rag_dedup_tier3_threshold,
            minhash_num_perm=config.rag_dedup_minhash_num_perm,
            semantic_limit=config.rag_dedup_semantic_limit,
        )


@dataclass
class _TenantState:
    by_hash: dict[str, str] = field(default_factory=dict)
    documents: dict[str, DedupDocument] = field(default_factory=dict)
    token_sets: dict[str, frozenset[str]] = field(default_factory=dict)
    lsh_index: Any | None = None
    minhashes: dict[str, Any] = field(default_factory=dict)


class DedupOrchestrator:
    """Run exact, near-duplicate, and semantic duplicate checks in order.

    The orchestrator keeps in-process exact and near-duplicate indexes for unit
    and no-infrastructure operation. Tier 3 remains a small protocol so
    production callers can adapt pgvector, while tests inject a fake store.
    """

    def __init__(
        self,
        *,
        config: RAGConfig | DedupConfig | None = None,
        semantic_store: SemanticDuplicateStore | None = None,
    ) -> None:
        self.config: DedupConfig = (
            config if isinstance(config, DedupConfig) else DedupConfig.from_rag_config(config)
        )
        self.semantic_store: SemanticDuplicateStore | None = semantic_store
        self._states: dict[str, _TenantState] = {}
        self._datasketch_module: Any | None = None
        self._datasketch_checked: bool = False
        self._datasketch_available: bool = False

    @property
    def datasketch_available(self) -> bool:
        """Return whether optional datasketch MinHash LSH is available."""

        _ = self._load_datasketch()
        return self._datasketch_available

    async def check(self, document: DedupDocument) -> DedupDecision:
        """Evaluate a document without mutating the deduplication indexes.

        Args:
            document: Candidate document to evaluate.

        Returns:
            Deterministic ingest or duplicate decision.
        """

        tenant_id = _normalize_tenant(document.tenant_id)
        content_hash = document.sha256_content_hash
        if not self.config.enabled:
            return DedupDecision(
                should_ingest=True,
                tier=DedupTier.DISABLED,
                document_id=document.document_id,
                tenant_id=tenant_id,
                content_hash=content_hash,
                match=None,
                reason="deduplication disabled",
            )

        state = self._state_for(tenant_id)
        if self.config.tier1_enabled:
            exact_id = state.by_hash.get(content_hash)
            if exact_id is not None:
                return self._duplicate_decision(
                    document=document,
                    tenant_id=tenant_id,
                    content_hash=content_hash,
                    match=DedupMatch(
                        document_id=exact_id,
                        tenant_id=tenant_id,
                        tier=DedupTier.TIER_1_EXACT_HASH,
                        score=1.0,
                        reason="exact sha256 content hash match",
                    ),
                )

        if self.config.tier2_enabled:
            tier2_match, fallback_used = self._tier2_match(state, tenant_id, document)
            if tier2_match is not None:
                return self._duplicate_decision(
                    document=document,
                    tenant_id=tenant_id,
                    content_hash=content_hash,
                    match=tier2_match,
                    fallback_used=fallback_used,
                )

        if self.config.tier3_enabled:
            tier3_match = await self._tier3_match(tenant_id, document)
            if tier3_match is not None:
                return self._duplicate_decision(
                    document=document,
                    tenant_id=tenant_id,
                    content_hash=content_hash,
                    match=tier3_match,
                )

        return DedupDecision(
            should_ingest=True,
            tier=DedupTier.UNIQUE,
            document_id=document.document_id,
            tenant_id=tenant_id,
            content_hash=content_hash,
            match=None,
            reason="no duplicate found",
            fallback_used=self.config.tier2_enabled and not self.datasketch_available,
        )

    async def check_and_record(self, document: DedupDocument) -> DedupDecision:
        """Evaluate a document and record it when it should be ingested.

        Args:
            document: Candidate document to evaluate and potentially index.

        Returns:
            The same deterministic decision as ``check``.
        """

        decision = await self.check(document)
        if decision.should_ingest and decision.tier != DedupTier.DISABLED:
            self.record_ingested(document)
        return decision

    def record_ingested(self, document: DedupDocument) -> None:
        """Record an already ingested document in tenant-scoped local indexes.

        Args:
            document: Document that was accepted into ingestion.
        """

        tenant_id = _normalize_tenant(document.tenant_id)
        state = self._state_for(tenant_id)
        content_hash = document.sha256_content_hash
        state.by_hash[content_hash] = document.document_id
        state.documents[document.document_id] = DedupDocument(
            document_id=document.document_id,
            tenant_id=tenant_id,
            text=document.text,
            content_hash=content_hash,
            embedding=document.embedding,
            metadata=dict(document.metadata),
        )
        token_set = frozenset(_tokens(document.text))
        state.token_sets[document.document_id] = token_set

        datasketch = self._load_datasketch()
        if datasketch is None:
            return
        minhash = self._make_minhash(token_set, datasketch)
        if minhash is None:
            return
        if state.lsh_index is None:
            state.lsh_index = datasketch.MinHashLSH(
                threshold=self.config.tier2_threshold,
                num_perm=self.config.minhash_num_perm,
            )
        lsh_index = cast(Any, state.lsh_index)
        lsh_index.insert(document.document_id, minhash)
        state.minhashes[document.document_id] = minhash

    def _state_for(self, tenant_id: str) -> _TenantState:
        state = self._states.get(tenant_id)
        if state is None:
            state = _TenantState()
            self._states[tenant_id] = state
        return state

    def _tier2_match(
        self,
        state: _TenantState,
        tenant_id: str,
        document: DedupDocument,
    ) -> tuple[DedupMatch | None, bool]:
        token_set = frozenset(_tokens(document.text))
        datasketch = self._load_datasketch()
        if datasketch is not None and state.lsh_index is not None:
            minhash = self._make_minhash(token_set, datasketch)
            if minhash is not None:
                candidate_ids = sorted(str(item) for item in state.lsh_index.query(minhash))
                match = self._best_token_match(state, tenant_id, token_set, candidate_ids)
                return match, False
        match = self._best_token_match(state, tenant_id, token_set, sorted(state.token_sets))
        return match, True

    def _best_token_match(
        self,
        state: _TenantState,
        tenant_id: str,
        token_set: frozenset[str],
        candidate_ids: Iterable[str],
    ) -> DedupMatch | None:
        best: DedupMatch | None = None
        for candidate_id in candidate_ids:
            existing_tokens = state.token_sets.get(candidate_id, frozenset())
            score = _jaccard(token_set, existing_tokens)
            if score < self.config.tier2_threshold:
                continue
            if best is None or (score, candidate_id) > (best.score, best.document_id):
                best = DedupMatch(
                    document_id=candidate_id,
                    tenant_id=tenant_id,
                    tier=DedupTier.TIER_2_MINHASH,
                    score=score,
                    reason="near-duplicate token signature match",
                    metadata={"threshold": f"{self.config.tier2_threshold:.3f}"},
                )
        return best

    async def _tier3_match(self, tenant_id: str, document: DedupDocument) -> DedupMatch | None:
        if self.semantic_store is None:
            logger.warning(
                "Tier 3 semantic dedup enabled without semantic_store; preserving ingest"
            )
            return None
        if document.embedding is None:
            logger.warning(
                "Tier 3 semantic dedup enabled without candidate embedding; preserving ingest"
            )
            return None
        try:
            matches = await self.semantic_store.find_semantic_duplicates(
                tenant_id=tenant_id,
                embedding=document.embedding,
                threshold=self.config.tier3_threshold,
                limit=self.config.semantic_limit,
            )
        except Exception as exc:
            logger.warning("Tier 3 semantic dedup lookup failed: %s", exc)
            return None
        scoped = [match for match in matches if match.tenant_id == tenant_id]
        if not scoped:
            return None
        return sorted(scoped, key=lambda match: (-match.score, match.document_id))[0]

    def _duplicate_decision(
        self,
        *,
        document: DedupDocument,
        tenant_id: str,
        content_hash: str,
        match: DedupMatch,
        fallback_used: bool = False,
    ) -> DedupDecision:
        return DedupDecision(
            should_ingest=False,
            tier=match.tier,
            document_id=document.document_id,
            tenant_id=tenant_id,
            content_hash=content_hash,
            match=match,
            reason=match.reason,
            fallback_used=fallback_used,
        )

    def _load_datasketch(self) -> Any | None:
        if self._datasketch_checked:
            return self._datasketch_module
        self._datasketch_checked = True
        try:
            self._datasketch_module = importlib.import_module("datasketch")
            self._datasketch_available = True
        except ImportError:
            self._datasketch_module = None
            self._datasketch_available = False
            logger.info("datasketch is unavailable; using deterministic near-duplicate fallback")
        return self._datasketch_module

    def _make_minhash(self, token_set: frozenset[str], datasketch: Any) -> Any | None:
        if not token_set:
            return None
        minhash = datasketch.MinHash(num_perm=self.config.minhash_num_perm)
        for token in sorted(token_set):
            minhash.update(token.encode("utf-8"))
        return minhash


def _normalize_tenant(tenant_id: str) -> str:
    tenant = tenant_id.strip()
    if not tenant:
        return DEFAULT_TENANT_ID
    return tenant


def _normalize_content_hash(content_hash: str) -> str:
    normalized = content_hash.removeprefix("sha256:").strip().lower()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError("content_hash must be a SHA-256 hex digest")
    return normalized


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if token}


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
