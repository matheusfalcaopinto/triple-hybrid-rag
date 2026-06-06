from __future__ import annotations

import json
from datetime import datetime

import pytest

from triple_hybrid_rag.contracts import (
    Claim,
    ClaimChain,
    ClaimChainLinkType,
    ClaimChainSourceType,
    ClaimLifecycleStatus,
    ClaimReviewStatus,
)
from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository, ProvenanceRepository

CREATED_AT = datetime(2026, 5, 7, 10, 0, 0)
UPDATED_AT = datetime(2026, 5, 7, 10, 15, 0)


def _claim(claim_id: str, *, tenant_id: str = "tenant-a", deleted: bool = False) -> Claim:
    metadata = {"source": "chain-test"}
    if deleted:
        metadata["lifecycle_status"] = "deleted"
    return Claim(
        claim_id=claim_id,
        tenant_id=tenant_id,
        claim_text=f"Claim text for {claim_id}.",
        normalized_claim_text=f"claim text for {claim_id}",
        source_document_id="11111111-6969-4000-8000-000000000001",
        source_chunk_id="11111111-6969-4000-8000-000000000002",
        source_span_id=f"span:{claim_id}",
        evidence_ids=[f"evidence:{claim_id}"],
        source_checksum=f"checksum:{claim_id}",
        extractor_id="claim-extractor",
        extractor_version="2026.05",
        compiler_model="claim-compiler-v1",
        model_id="claim-model",
        provider="local",
        provider_version="v1",
        extraction_strategy="sentence-boundary-v1",
        confidence=0.9,
        review_status=ClaimReviewStatus.APPROVED,
        metadata=metadata,
        created_at=CREATED_AT,
        updated_at=UPDATED_AT,
    )


def _chain(
    *,
    source_claim_id: str = "claim-new",
    target_claim_id: str = "claim-old",
    link_type: str = "supersedes",
    source_event_id: str = "review-event-1",
) -> ClaimChain:
    return ClaimChain.create(
        tenant_id="tenant-a",
        source_claim_id=source_claim_id,
        target_claim_id=target_claim_id,
        link_type=link_type,
        source_type=ClaimChainSourceType.REVIEW_ACTION,
        source_event_id=source_event_id,
        reviewer_subject_id="reviewer-1",
        confidence=0.8,
        metadata={"reason": "manual review", "nested": {"b": 2, "a": 1}},
        created_at=CREATED_AT,
        updated_at=UPDATED_AT,
    )


class FakeClaimChainConnection:
    def __init__(self) -> None:
        self.claim_rows: dict[tuple[str, str], dict[str, object]] = {}
        self.chain_rows: dict[tuple[str, str], dict[str, object]] = {}

    async def fetchrow(self, sql: str, *args: object) -> dict[str, object] | None:
        normalized_sql = " ".join(sql.lower().split())
        if "from rag_claims" in normalized_sql:
            tenant_id = str(args[0])
            claim_id = str(args[1])
            row = self.claim_rows.get((tenant_id, claim_id))
            if row is None:
                return None
            if "select metadata" in normalized_sql:
                return {"metadata": row.get("metadata", {})}
            return {"exists": 1}
        if "with recursive supersession_path" in normalized_sql:
            tenant_id = str(args[0])
            start_claim_id = str(args[1])
            target_claim_id = str(args[2])
            return (
                {"exists": 1}
                if self._has_supersession_path(
                    tenant_id=tenant_id,
                    start_claim_id=start_claim_id,
                    target_claim_id=target_claim_id,
                )
                else None
            )
        if "from rag_claim_chains" not in normalized_sql:
            return None
        tenant_id = str(args[0])
        rows = [row for key, row in self.chain_rows.items() if key[0] == tenant_id]
        if "source_event_id = $2" in normalized_sql:
            source_event_id = str(args[1])
            for row in rows:
                if row["source_event_id"] == source_event_id:
                    return {
                        "chain_id": row["chain_id"],
                        "canonical_payload_hash": row["canonical_payload_hash"],
                    }
            return None
        if "chain_id = $2" in normalized_sql:
            return {"exists": 1} if (tenant_id, str(args[1])) in self.chain_rows else None
        if "source_claim_id = $2" in normalized_sql and "source_event_id = $5" in normalized_sql:
            source_claim_id = str(args[1])
            target_claim_id = str(args[2])
            link_type = str(args[3])
            source_event_id = str(args[4])
            return next(
                (
                    {"exists": 1}
                    for row in rows
                    if row["source_claim_id"] == source_claim_id
                    and row["target_claim_id"] == target_claim_id
                    and row["link_type"] == link_type
                    and row["source_event_id"] == source_event_id
                ),
                None,
            )
        if (
            "target_claim_id = $2" in normalized_sql
            and "link_type = 'supersedes'" in normalized_sql
        ):
            target_claim_id = str(args[1])
            return next(
                (
                    {"exists": 1}
                    for row in rows
                    if row["target_claim_id"] == target_claim_id
                    and row["link_type"] == "supersedes"
                ),
                None,
            )
        if "link_type = 'contradicts'" in normalized_sql:
            source_claim_id = str(args[1])
            target_claim_id = str(args[2])
            return next(
                (
                    {"exists": 1}
                    for row in rows
                    if row["link_type"] == "contradicts"
                    and {row["source_claim_id"], row["target_claim_id"]}
                    == {source_claim_id, target_claim_id}
                ),
                None,
            )
        return None

    async def execute(self, sql: str, *args: object) -> str:
        if "insert into rag_claim_chains" not in sql.lower():
            return "INSERT 0 0"
        row: dict[str, object] = {
            "tenant_id": str(args[0]),
            "chain_id": str(args[1]),
            "source_claim_id": str(args[2]),
            "target_claim_id": str(args[3]),
            "link_type": str(args[4]),
            "status_effect": str(args[5]),
            "source_type": str(args[6]),
            "source_event_id": str(args[7]),
            "canonical_payload_hash": str(args[13]),
        }
        self.chain_rows[(str(row["tenant_id"]), str(row["chain_id"]))] = row
        return "INSERT 0 1"

    def _has_supersession_path(
        self, *, tenant_id: str, start_claim_id: str, target_claim_id: str
    ) -> bool:
        frontier = [start_claim_id]
        visited: set[str] = set()
        while frontier:
            current = frontier.pop()
            if current == target_claim_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            frontier.extend(
                str(row["target_claim_id"])
                for key, row in self.chain_rows.items()
                if key[0] == tenant_id
                and row["link_type"] == "supersedes"
                and row["source_claim_id"] == current
            )
        return False


def _seed_fake_claims(connection: FakeClaimChainConnection, *claim_ids: str) -> None:
    for claim_id in claim_ids:
        connection.claim_rows[("tenant-a", claim_id)] = {"metadata": {"source": "fake-db"}}


def test_claim_chain_link_types_round_trip() -> None:
    expected_statuses = {
        "supersedes": ClaimLifecycleStatus.SUPERSEDED,
        "contradicts": ClaimLifecycleStatus.DISPUTED,
        "invalidates": ClaimLifecycleStatus.INVALIDATED,
    }

    for index, (link_type, expected_status) in enumerate(expected_statuses.items(), start=1):
        chain = ClaimChain.create(
            tenant_id="tenant-a",
            source_claim_id=f"claim-source-{index}",
            target_claim_id=f"claim-target-{index}",
            link_type=link_type,
            source_type=ClaimChainSourceType.MANUAL_IMPORT_METADATA,
            source_event_id=f"event-{index}",
            confidence=0.7,
            metadata={"link_type": link_type},
            created_at=CREATED_AT,
            updated_at=UPDATED_AT,
        )

        restored = ClaimChain.from_json(chain.to_json())

        assert restored == chain
        assert restored.link_type.value == link_type
        assert restored.status_effect is expected_status
        assert restored.source_type is ClaimChainSourceType.MANUAL_IMPORT_METADATA
        assert list(json.loads(chain.to_json()).keys()) == sorted(chain.to_dict())


@pytest.mark.asyncio
async def test_claim_chain_rejects_cross_tenant_link() -> None:
    repository = ProvenanceRepository()
    await repository.put_claim(_claim("claim-new"))
    await repository.put_claim(_claim("claim-other", tenant_id="tenant-b"))

    with pytest.raises(ValueError, match="same tenant"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-new",
            target_claim_id="claim-other",
            link_type="contradicts",
            source_type="promotion_conflict",
            source_event_id="event-cross-tenant",
        )

    assert await repository.list_claim_chains("tenant-a") == []


def test_claim_chain_rejects_self_link() -> None:
    with pytest.raises(ValueError, match="itself"):
        _chain(source_claim_id="claim-a", target_claim_id="claim-a")


@pytest.mark.asyncio
async def test_claim_chain_rejects_supersession_cycle() -> None:
    repository = ProvenanceRepository()
    for claim_id in ["claim-a", "claim-b"]:
        await repository.put_claim(_claim(claim_id))
    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-b",
        target_claim_id="claim-a",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="supersedes-1",
    )

    with pytest.raises(ValueError, match="cycle"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-a",
            target_claim_id="claim-b",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="supersedes-cycle",
        )


@pytest.mark.asyncio
async def test_chain_status_precedence_is_deterministic() -> None:
    repository = ProvenanceRepository()
    for claim_id in ["claim-new", "claim-old", "claim-conflict", "claim-deleted"]:
        await repository.put_claim(_claim(claim_id, deleted=claim_id == "claim-deleted"))
    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-new",
        target_claim_id="claim-old",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="review-supersedes",
    )
    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-conflict",
        target_claim_id="claim-old",
        link_type="contradicts",
        source_type="promotion_conflict",
        source_event_id="review-contradicts",
    )
    await repository.invalidate_claim_administratively(
        tenant_id="tenant-a",
        target_claim_id="claim-old",
        source_event_id="admin-invalidation-1",
    )

    assert (
        await repository.derive_claim_lifecycle_status(tenant_id="tenant-a", claim_id="claim-new")
        is ClaimLifecycleStatus.ACTIVE
    )
    assert (
        await repository.derive_claim_lifecycle_status(
            tenant_id="tenant-a", claim_id="claim-conflict"
        )
        is ClaimLifecycleStatus.DISPUTED
    )
    assert (
        await repository.derive_claim_lifecycle_status(tenant_id="tenant-a", claim_id="claim-old")
        is ClaimLifecycleStatus.INVALIDATED
    )
    assert (
        await repository.derive_claim_lifecycle_status(
            tenant_id="tenant-a", claim_id="claim-deleted"
        )
        is ClaimLifecycleStatus.DELETED
    )


@pytest.mark.asyncio
async def test_idempotency_replay_with_different_payload_fails() -> None:
    repository = ProvenanceRepository()
    await repository.put_claim(_claim("claim-new"))
    await repository.put_claim(_claim("claim-old"))
    chain = _chain()

    first = await repository.put_claim_chain(chain)

    with pytest.raises(ValueError, match="replay conflicts"):
        await repository.put_claim_chain(
            _chain(source_claim_id="claim-old", target_claim_id="claim-new")
        )

    assert await repository.list_claim_chains("tenant-a") == [first]


@pytest.mark.asyncio
async def test_async_repository_mirrors_claim_chain_validation_before_insert() -> None:
    connection = FakeClaimChainConnection()
    _seed_fake_claims(connection, "claim-a", "claim-b", "claim-c", "claim-deleted")
    connection.claim_rows[("tenant-a", "claim-deleted")] = {
        "metadata": {"lifecycle_status": "deleted"}
    }
    repository = AsyncDBProvenanceRepository(connection)

    await repository.put_claim_chain(
        ClaimChain.create(
            tenant_id="tenant-a",
            source_claim_id="claim-a",
            target_claim_id="claim-b",
            link_type="contradicts",
            source_type="promotion_conflict",
            source_event_id="conflict-1",
        )
    )
    with pytest.raises(ValueError, match="duplicate active unordered contradiction"):
        await repository.put_claim_chain(
            ClaimChain.create(
                tenant_id="tenant-a",
                source_claim_id="claim-b",
                target_claim_id="claim-a",
                link_type="contradicts",
                source_type="promotion_conflict",
                source_event_id="conflict-2",
            )
        )

    await repository.put_claim_chain(
        ClaimChain.create(
            tenant_id="tenant-a",
            source_claim_id="claim-a",
            target_claim_id="claim-c",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="supersedes-1",
        )
    )
    with pytest.raises(ValueError, match="already has an active supersedes"):
        await repository.put_claim_chain(
            ClaimChain.create(
                tenant_id="tenant-a",
                source_claim_id="claim-b",
                target_claim_id="claim-c",
                link_type="supersedes",
                source_type="review_action",
                source_event_id="supersedes-2",
            )
        )
    with pytest.raises(ValueError, match="cycle"):
        await repository.put_claim_chain(
            ClaimChain.create(
                tenant_id="tenant-a",
                source_claim_id="claim-c",
                target_claim_id="claim-a",
                link_type="supersedes",
                source_type="review_action",
                source_event_id="supersedes-cycle",
            )
        )
    with pytest.raises(ValueError, match="soft-deleted source"):
        await repository.put_claim_chain(
            ClaimChain.create(
                tenant_id="tenant-a",
                source_claim_id="claim-deleted",
                target_claim_id="claim-a",
                link_type="invalidates",
                source_type="invalidation_event",
                source_event_id="invalidates-1",
            )
        )


def test_claim_chain_contract_round_trips_with_deterministic_json_order() -> None:
    chain = _chain()

    payload = chain.to_dict()
    restored = ClaimChain.from_json(chain.to_json())

    assert restored == chain
    assert payload == {
        "chain_id": chain.chain_id,
        "tenant_id": "tenant-a",
        "source_claim_id": "claim-new",
        "target_claim_id": "claim-old",
        "link_type": "supersedes",
        "status_effect": "superseded",
        "source_type": "review_action",
        "source_event_id": "review-event-1",
        "reviewer_subject_id": "reviewer-1",
        "confidence": 0.8,
        "metadata": {"reason": "manual review", "nested": {"b": 2, "a": 1}},
        "created_at": CREATED_AT.isoformat(),
        "updated_at": UPDATED_AT.isoformat(),
        "canonical_payload_hash": chain.canonical_payload_hash,
    }
    assert list(json.loads(chain.to_json()).keys()) == sorted(payload)
    assert chain.canonical_payload_hash.startswith("claim_chain_v1:sha256:")


def test_claim_chain_contract_rejects_invalid_enums_self_links_and_confidence() -> None:
    with pytest.raises(ValueError, match="not-a-link"):
        _chain(link_type="not-a-link")
    with pytest.raises(ValueError, match="itself"):
        _chain(source_claim_id="claim-a", target_claim_id="claim-a")
    with pytest.raises(ValueError, match="between 0 and 1"):
        ClaimChain.create(
            tenant_id="tenant-a",
            source_claim_id="claim-a",
            target_claim_id="claim-b",
            link_type=ClaimChainLinkType.CONTRADICTS,
            source_type=ClaimChainSourceType.PROMOTION_CONFLICT,
            source_event_id="event-1",
            confidence=1.5,
        )


@pytest.mark.asyncio
async def test_repository_enforces_tenant_safety_idempotency_and_replay_conflicts() -> None:
    repository = ProvenanceRepository()
    await repository.put_claim(_claim("claim-new"))
    await repository.put_claim(_claim("claim-old"))
    await repository.put_claim(_claim("claim-other", tenant_id="tenant-b"))

    chain = _chain()
    first = await repository.put_claim_chain(chain)
    second = await repository.put_claim_chain(chain)

    assert first == second
    assert await repository.list_claim_chains("tenant-a") == [chain]
    with pytest.raises(ValueError, match="same tenant"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-new",
            target_claim_id="claim-other",
            link_type="contradicts",
            source_type="promotion_conflict",
            source_event_id="event-cross-tenant",
        )
    with pytest.raises(ValueError, match="replay conflicts"):
        await repository.put_claim_chain(
            _chain(source_claim_id="claim-old", target_claim_id="claim-new")
        )


@pytest.mark.asyncio
async def test_repository_rejects_duplicate_contradictions_superseders_and_cycles() -> None:
    repository = ProvenanceRepository()
    for claim_id in ["claim-a", "claim-b", "claim-c"]:
        await repository.put_claim(_claim(claim_id))

    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-a",
        target_claim_id="claim-b",
        link_type="contradicts",
        source_type="promotion_conflict",
        source_event_id="conflict-1",
    )
    with pytest.raises(ValueError, match="duplicate active unordered contradiction"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-b",
            target_claim_id="claim-a",
            link_type="contradicts",
            source_type="promotion_conflict",
            source_event_id="conflict-2",
        )

    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-a",
        target_claim_id="claim-c",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="supersedes-1",
    )
    with pytest.raises(ValueError, match="already has an active supersedes"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-b",
            target_claim_id="claim-c",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="supersedes-2",
        )
    with pytest.raises(ValueError, match="cycle"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-c",
            target_claim_id="claim-a",
            link_type="supersedes",
            source_type="review_action",
            source_event_id="supersedes-cycle",
        )


@pytest.mark.asyncio
async def test_lifecycle_derivation_uses_required_precedence_and_admin_invalidation() -> None:
    repository = ProvenanceRepository()
    for claim_id in ["claim-new", "claim-old", "claim-conflict", "claim-deleted"]:
        await repository.put_claim(_claim(claim_id, deleted=claim_id == "claim-deleted"))

    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-new",
        target_claim_id="claim-old",
        link_type="supersedes",
        source_type="review_action",
        source_event_id="review-supersedes",
    )
    await repository.create_claim_chain(
        tenant_id="tenant-a",
        source_claim_id="claim-conflict",
        target_claim_id="claim-old",
        link_type="contradicts",
        source_type="promotion_conflict",
        source_event_id="review-contradicts",
    )

    assert (
        await repository.derive_claim_lifecycle_status(tenant_id="tenant-a", claim_id="claim-new")
        is ClaimLifecycleStatus.ACTIVE
    )
    assert (
        await repository.derive_claim_lifecycle_status(
            tenant_id="tenant-a", claim_id="claim-conflict"
        )
        is ClaimLifecycleStatus.DISPUTED
    )
    assert (
        await repository.derive_claim_lifecycle_status(tenant_id="tenant-a", claim_id="claim-old")
        is ClaimLifecycleStatus.SUPERSEDED
    )

    status = await repository.invalidate_claim_administratively(
        tenant_id="tenant-a",
        target_claim_id="claim-old",
        source_event_id="admin-invalidation-1",
        reviewer_subject_id="reviewer-1",
    )

    assert status is ClaimLifecycleStatus.INVALIDATED
    assert (
        await repository.derive_claim_lifecycle_status(tenant_id="tenant-a", claim_id="claim-old")
        is ClaimLifecycleStatus.INVALIDATED
    )
    assert (
        await repository.derive_claim_lifecycle_status(
            tenant_id="tenant-a", claim_id="claim-deleted"
        )
        is ClaimLifecycleStatus.DELETED
    )
    assert all(
        chain.source_claim_id != chain.target_claim_id
        for chain in await repository.list_claim_chains("tenant-a")
    )


@pytest.mark.asyncio
async def test_repository_rejects_soft_deleted_source_claims() -> None:
    repository = ProvenanceRepository()
    await repository.put_claim(_claim("claim-deleted", deleted=True))
    await repository.put_claim(_claim("claim-target"))

    with pytest.raises(ValueError, match="soft-deleted source"):
        await repository.create_claim_chain(
            tenant_id="tenant-a",
            source_claim_id="claim-deleted",
            target_claim_id="claim-target",
            link_type="invalidates",
            source_type="invalidation_event",
            source_event_id="invalidates-1",
        )
