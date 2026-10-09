"""Account and tenant-membership contract tests."""

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.jwt import create_access_token
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User, UserInvitation


def _auth_headers(user_id: str) -> dict[str, str]:
    token = create_access_token(data={"sub": user_id}, expires_delta=None)
    return {"Authorization": f"Bearer {token}"}


async def _seed_user(
    session: AsyncSession,
    *,
    user_id: str,
    establishment_id: str,
    role: str,
    is_superuser: bool = False,
) -> User:
    establishment = await session.get(Establishment, establishment_id)
    if establishment is None:
        establishment = Establishment(id=establishment_id, name=f"{establishment_id} Clinic")
        session.add(establishment)

    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="hash",
        display_name=user_id.replace("_", " ").title(),
        is_active=True,
        is_superuser=is_superuser,
        default_establishment_id=establishment_id,
    )
    membership = EstablishmentUser(
        id=f"member_{user_id}_{establishment_id}",
        establishment_id=establishment_id,
        user_id=user_id,
        role=role,
    )
    session.add_all([user, membership])
    await session.flush()
    return user


async def _membership_role(
    session: AsyncSession,
    *,
    user_id: str,
    establishment_id: str,
) -> str:
    membership = await session.scalar(
        select(EstablishmentUser).where(
            EstablishmentUser.user_id == user_id,
            EstablishmentUser.establishment_id == establishment_id,
        )
    )
    assert membership is not None
    return membership.role


async def _membership_exists(
    session: AsyncSession,
    *,
    user_id: str,
    establishment_id: str,
) -> bool:
    membership = await session.scalar(
        select(EstablishmentUser).where(
            EstablishmentUser.user_id == user_id,
            EstablishmentUser.establishment_id == establishment_id,
        )
    )
    return membership is not None


@pytest.mark.asyncio
async def test_global_user_update_rejects_role_field(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await _seed_user(
        db_session,
        user_id="profile_operator",
        establishment_id="est_profile",
        role="operator",
    )

    response = await client.patch(
        f"/api/v1/users/{user.id}",
        json={"display_name": "New Name", "role": "admin"},
        headers=_auth_headers(user.id),
    )

    assert response.status_code == 422
    membership = await db_session.scalar(
        select(EstablishmentUser).where(EstablishmentUser.user_id == user.id)
    )
    assert membership is not None
    assert membership.role == "operator"


@pytest.mark.asyncio
async def test_global_superuser_update_rejects_role_field(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await _seed_user(
        db_session,
        user_id="profile_superuser",
        establishment_id="est_super_profile",
        role="admin",
        is_superuser=True,
    )

    response = await client.patch(
        f"/api/v1/users/{user.id}",
        json={"role": "viewer"},
        headers=_auth_headers(user.id),
    )

    assert response.status_code == 422
    assert await _membership_role(
        db_session,
        user_id=user.id,
        establishment_id="est_super_profile",
    ) == "admin"


@pytest.mark.asyncio
async def test_global_profile_update_preserves_membership_role(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await _seed_user(
        db_session,
        user_id="profile_update",
        establishment_id="est_profile_update",
        role="operator",
    )

    response = await client.patch(
        f"/api/v1/users/{user.id}",
        json={"display_name": "Updated Profile Name"},
        headers=_auth_headers(user.id),
    )

    assert response.status_code == 200
    assert response.json()["display_name"] == "Updated Profile Name"
    assert await _membership_role(
        db_session,
        user_id=user.id,
        establishment_id="est_profile_update",
    ) == "operator"


@pytest.mark.asyncio
async def test_tenant_admin_updates_membership_role(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="role_admin",
        establishment_id="est_roles",
        role="admin",
    )
    member = await _seed_user(
        db_session,
        user_id="role_member",
        establishment_id="est_roles",
        role="viewer",
    )

    response = await client.patch(
        f"/api/v1/establishments/est_roles/users/{member.id}",
        json={"role": "operator"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    assert response.json() == {
        "establishment_id": "est_roles",
        "establishment_name": "est_roles Clinic",
        "role": "operator",
    }
    membership = await db_session.scalar(
        select(EstablishmentUser).where(
            EstablishmentUser.user_id == member.id,
            EstablishmentUser.establishment_id == "est_roles",
        )
    )
    assert membership is not None
    assert membership.role == "operator"


@pytest.mark.asyncio
async def test_list_establishment_users_returns_tenant_membership_roles(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="list_admin",
        establishment_id="est_list",
        role="admin",
    )
    viewer = await _seed_user(
        db_session,
        user_id="list_viewer",
        establishment_id="est_list",
        role="viewer",
    )
    db_session.add(Establishment(id="est_list_other", name="Other Tenant"))
    db_session.add(
        EstablishmentUser(
            id="member_list_viewer_other",
            establishment_id="est_list_other",
            user_id=viewer.id,
            role="admin",
        )
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/establishments/est_list/users",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    members = {member["id"]: member for member in response.json()}
    assert members[admin.id]["establishment_id"] == "est_list"
    assert members[admin.id]["role"] == "admin"
    assert members[viewer.id]["establishment_id"] == "est_list"
    assert members[viewer.id]["role"] == "viewer"
    assert members[viewer.id]["default_establishment_id"] is None


@pytest.mark.asyncio
async def test_superuser_list_missing_establishment_returns_404(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    superuser = await _seed_user(
        db_session,
        user_id="missing_est_superuser",
        establishment_id="est_super_home",
        role="admin",
        is_superuser=True,
    )

    response = await client.get(
        "/api/v1/establishments/does_not_exist/users",
        headers=_auth_headers(superuser.id),
    )

    assert response.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["operator", "viewer"])
async def test_non_admin_membership_role_update_denied(
    client: AsyncClient,
    db_session: AsyncSession,
    role: str,
) -> None:
    actor = await _seed_user(
        db_session,
        user_id=f"{role}_actor",
        establishment_id=f"est_{role}_denied",
        role=role,
    )
    target = await _seed_user(
        db_session,
        user_id=f"{role}_target",
        establishment_id=f"est_{role}_denied",
        role="viewer",
    )

    response = await client.patch(
        f"/api/v1/establishments/est_{role}_denied/users/{target.id}",
        json={"role": "operator"},
        headers=_auth_headers(actor.id),
    )

    assert response.status_code == 403
    assert await _membership_role(
        db_session,
        user_id=target.id,
        establishment_id=f"est_{role}_denied",
    ) == "viewer"


@pytest.mark.asyncio
async def test_tenant_admin_cannot_update_other_tenant_membership(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="tenant_a_admin",
        establishment_id="est_a",
        role="admin",
    )
    target = await _seed_user(
        db_session,
        user_id="tenant_b_member",
        establishment_id="est_b",
        role="viewer",
    )

    response = await client.patch(
        f"/api/v1/establishments/est_b/users/{target.id}",
        json={"role": "operator"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 403
    membership = await db_session.scalar(
        select(EstablishmentUser).where(
            EstablishmentUser.user_id == target.id,
            EstablishmentUser.establishment_id == "est_b",
        )
    )
    assert membership is not None
    assert membership.role == "viewer"


@pytest.mark.asyncio
async def test_tenant_role_update_preserves_same_user_other_tenant_membership(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="multi_tenant_admin",
        establishment_id="est_multi_one",
        role="admin",
    )
    target = await _seed_user(
        db_session,
        user_id="multi_tenant_member",
        establishment_id="est_multi_one",
        role="viewer",
    )
    db_session.add(Establishment(id="est_multi_two", name="Second Tenant"))
    db_session.add(
        EstablishmentUser(
            id="member_multi_tenant_member_est_multi_two",
            establishment_id="est_multi_two",
            user_id=target.id,
            role="admin",
        )
    )
    await db_session.flush()

    response = await client.patch(
        f"/api/v1/establishments/est_multi_one/users/{target.id}",
        json={"role": "operator"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    assert await _membership_role(
        db_session,
        user_id=target.id,
        establishment_id="est_multi_one",
    ) == "operator"
    assert await _membership_role(
        db_session,
        user_id=target.id,
        establishment_id="est_multi_two",
    ) == "admin"


@pytest.mark.asyncio
async def test_last_tenant_admin_cannot_be_demoted(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="last_admin",
        establishment_id="est_last_admin",
        role="admin",
    )
    await _seed_user(
        db_session,
        user_id="last_admin_operator",
        establishment_id="est_last_admin",
        role="operator",
    )

    response = await client.patch(
        f"/api/v1/establishments/est_last_admin/users/{admin.id}",
        json={"role": "viewer"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 409
    await db_session.refresh(admin.memberships[0])
    assert admin.memberships[0].role == "admin"


@pytest.mark.asyncio
async def test_membership_role_update_returns_404_for_missing_target(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="missing_target_admin",
        establishment_id="est_missing_target",
        role="admin",
    )

    response = await client.patch(
        "/api/v1/establishments/est_missing_target/users/not_a_member",
        json={"role": "operator"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_membership_role_update_rejects_invalid_role(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="invalid_role_admin",
        establishment_id="est_invalid_role",
        role="admin",
    )
    target = await _seed_user(
        db_session,
        user_id="invalid_role_target",
        establishment_id="est_invalid_role",
        role="viewer",
    )

    response = await client.patch(
        f"/api/v1/establishments/est_invalid_role/users/{target.id}",
        json={"role": "owner"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 422
    assert await _membership_role(
        db_session,
        user_id=target.id,
        establishment_id="est_invalid_role",
    ) == "viewer"


@pytest.mark.asyncio
async def test_new_user_invitation_returns_pending_until_manual_delivery(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="invite_admin",
        establishment_id="est_invite",
        role="admin",
    )

    response = await client.post(
        "/api/v1/establishments/est_invite/users",
        json={"email": "new-invitee@example.com", "role": "viewer"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "pending"

    invitation = await db_session.scalar(
        select(UserInvitation).where(UserInvitation.email == "new-invitee@example.com")
    )
    assert invitation is not None
    assert body["invitation_id"] == invitation.id
    assert invitation.status == "pending"


@pytest.mark.asyncio
async def test_existing_user_invitation_adds_membership_without_pending_delivery(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="existing_invite_admin",
        establishment_id="est_existing_invite",
        role="admin",
    )
    existing_user = await _seed_user(
        db_session,
        user_id="existing_invitee",
        establishment_id="est_existing_home",
        role="viewer",
    )

    response = await client.post(
        "/api/v1/establishments/est_existing_invite/users",
        json={"email": existing_user.email, "role": "operator"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "added"
    assert body["invitation_id"].startswith("direct_eu_")
    assert await _membership_role(
        db_session,
        user_id=existing_user.id,
        establishment_id="est_existing_invite",
    ) == "operator"
    assert await _membership_role(
        db_session,
        user_id=existing_user.id,
        establishment_id="est_existing_home",
    ) == "viewer"


@pytest.mark.asyncio
async def test_existing_user_duplicate_membership_is_rejected(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="duplicate_invite_admin",
        establishment_id="est_duplicate_invite",
        role="admin",
    )
    existing_user = await _seed_user(
        db_session,
        user_id="duplicate_invitee",
        establishment_id="est_duplicate_invite",
        role="viewer",
    )

    response = await client.post(
        "/api/v1/establishments/est_duplicate_invite/users",
        json={"email": existing_user.email, "role": "operator"},
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 409
    assert await _membership_role(
        db_session,
        user_id=existing_user.id,
        establishment_id="est_duplicate_invite",
    ) == "viewer"


@pytest.mark.asyncio
@pytest.mark.parametrize("actor_role", ["operator", "viewer"])
async def test_non_admin_membership_add_and_remove_denied(
    client: AsyncClient,
    db_session: AsyncSession,
    actor_role: str,
) -> None:
    actor = await _seed_user(
        db_session,
        user_id=f"{actor_role}_membership_write_actor",
        establishment_id=f"est_{actor_role}_membership_write",
        role=actor_role,
    )
    invitee = await _seed_user(
        db_session,
        user_id=f"{actor_role}_membership_write_invitee",
        establishment_id=f"est_{actor_role}_membership_write_home",
        role="viewer",
    )
    target = await _seed_user(
        db_session,
        user_id=f"{actor_role}_membership_write_target",
        establishment_id=f"est_{actor_role}_membership_write",
        role="viewer",
    )

    add_response = await client.post(
        f"/api/v1/establishments/est_{actor_role}_membership_write/users",
        json={"email": invitee.email, "role": "operator"},
        headers=_auth_headers(actor.id),
    )
    remove_response = await client.delete(
        f"/api/v1/establishments/est_{actor_role}_membership_write/users/{target.id}",
        headers=_auth_headers(actor.id),
    )

    assert add_response.status_code == 403
    assert remove_response.status_code == 403
    assert not await _membership_exists(
        db_session,
        user_id=invitee.id,
        establishment_id=f"est_{actor_role}_membership_write",
    )
    assert await _membership_exists(
        db_session,
        user_id=target.id,
        establishment_id=f"est_{actor_role}_membership_write",
    )


@pytest.mark.asyncio
async def test_nonmember_membership_add_and_remove_denied(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    actor = await _seed_user(
        db_session,
        user_id="nonmember_membership_write_actor",
        establishment_id="est_nonmember_actor_home",
        role="admin",
    )
    invitee = await _seed_user(
        db_session,
        user_id="nonmember_membership_write_invitee",
        establishment_id="est_nonmember_invitee_home",
        role="viewer",
    )
    target = await _seed_user(
        db_session,
        user_id="nonmember_membership_write_target",
        establishment_id="est_nonmember_target",
        role="viewer",
    )

    add_response = await client.post(
        "/api/v1/establishments/est_nonmember_target/users",
        json={"email": invitee.email, "role": "operator"},
        headers=_auth_headers(actor.id),
    )
    remove_response = await client.delete(
        f"/api/v1/establishments/est_nonmember_target/users/{target.id}",
        headers=_auth_headers(actor.id),
    )

    assert add_response.status_code == 403
    assert remove_response.status_code == 403
    assert not await _membership_exists(
        db_session,
        user_id=invitee.id,
        establishment_id="est_nonmember_target",
    )
    assert await _membership_exists(
        db_session,
        user_id=target.id,
        establishment_id="est_nonmember_target",
    )


@pytest.mark.asyncio
async def test_superuser_membership_writes_to_missing_establishment_return_404(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    superuser = await _seed_user(
        db_session,
        user_id="missing_write_superuser",
        establishment_id="est_missing_write_home",
        role="admin",
        is_superuser=True,
    )
    invitee = await _seed_user(
        db_session,
        user_id="missing_write_invitee",
        establishment_id="est_missing_write_invitee_home",
        role="viewer",
    )

    add_response = await client.post(
        "/api/v1/establishments/does_not_exist/users",
        json={"email": invitee.email, "role": "operator"},
        headers=_auth_headers(superuser.id),
    )
    remove_response = await client.delete(
        "/api/v1/establishments/does_not_exist/users/missing_write_invitee",
        headers=_auth_headers(superuser.id),
    )

    assert add_response.status_code == 404
    assert remove_response.status_code == 404
    assert not await _membership_exists(
        db_session,
        user_id=invitee.id,
        establishment_id="does_not_exist",
    )


@pytest.mark.asyncio
async def test_zero_membership_superuser_manages_valid_tenant_without_joining_it(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    db_session.add(Establishment(id="est_zero_superuser", name="Zero Superuser Tenant"))
    superuser = User(
        id="zero_membership_superuser",
        email="zero-membership-superuser@example.com",
        hashed_password="hash",
        display_name="Zero Membership Superuser",
        is_active=True,
        is_superuser=True,
    )
    tenant_admin = User(
        id="zero_superuser_tenant_admin",
        email="zero-superuser-tenant-admin@example.com",
        hashed_password="hash",
        display_name="Zero Superuser Tenant Admin",
        is_active=True,
    )
    invitee = User(
        id="zero_superuser_invitee",
        email="zero-superuser-invitee@example.com",
        hashed_password="hash",
        display_name="Zero Superuser Invitee",
        is_active=True,
    )
    db_session.add_all([superuser, tenant_admin, invitee])
    await db_session.flush()
    db_session.add(
        EstablishmentUser(
            id="member_zero_superuser_tenant_admin",
            establishment_id="est_zero_superuser",
            user_id=tenant_admin.id,
            role="admin",
        )
    )
    await db_session.flush()

    me_response = await client.get(
        "/api/v1/auth/me",
        headers=_auth_headers(superuser.id),
    )
    list_response = await client.get(
        "/api/v1/establishments/est_zero_superuser/users",
        headers=_auth_headers(superuser.id),
    )
    add_response = await client.post(
        "/api/v1/establishments/est_zero_superuser/users",
        json={"email": invitee.email, "role": "admin"},
        headers=_auth_headers(superuser.id),
    )
    patch_response = await client.patch(
        f"/api/v1/establishments/est_zero_superuser/users/{invitee.id}",
        json={"role": "viewer"},
        headers=_auth_headers(superuser.id),
    )
    delete_response = await client.delete(
        f"/api/v1/establishments/est_zero_superuser/users/{invitee.id}",
        headers=_auth_headers(superuser.id),
    )

    assert me_response.status_code == 200
    assert me_response.json()["user"]["is_superuser"] is True
    assert me_response.json()["memberships"] == []
    assert list_response.status_code == 200
    assert {
        member["id"]: {
            "establishment_id": member["establishment_id"],
            "role": member["role"],
        }
        for member in list_response.json()
    } == {
        tenant_admin.id: {
            "establishment_id": "est_zero_superuser",
            "role": "admin",
        }
    }
    assert add_response.status_code == 201
    assert add_response.json()["status"] == "added"
    assert patch_response.status_code == 200
    assert patch_response.json()["role"] == "viewer"
    assert delete_response.status_code == 200
    assert delete_response.json() == {"message": "User removed from establishment"}
    assert await db_session.get(User, superuser.id) is not None
    assert await db_session.get(User, invitee.id) is not None
    assert not await _membership_exists(
        db_session,
        user_id=superuser.id,
        establishment_id="est_zero_superuser",
    )
    assert not await _membership_exists(
        db_session,
        user_id=invitee.id,
        establishment_id="est_zero_superuser",
    )
    assert await _membership_role(
        db_session,
        user_id=tenant_admin.id,
        establishment_id="est_zero_superuser",
    ) == "admin"


@pytest.mark.asyncio
async def test_tenant_admin_removes_membership_without_deleting_account_or_other_memberships(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="remove_admin",
        establishment_id="est_remove_one",
        role="admin",
    )
    target = await _seed_user(
        db_session,
        user_id="remove_target",
        establishment_id="est_remove_one",
        role="viewer",
    )
    db_session.add(Establishment(id="est_remove_two", name="Second Remove Tenant"))
    db_session.add(
        EstablishmentUser(
            id="member_remove_target_est_remove_two",
            establishment_id="est_remove_two",
            user_id=target.id,
            role="operator",
        )
    )
    await db_session.flush()

    response = await client.delete(
        f"/api/v1/establishments/est_remove_one/users/{target.id}",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    assert response.json() == {"message": "User removed from establishment"}
    assert await db_session.get(User, target.id) is not None
    assert not await _membership_exists(
        db_session,
        user_id=target.id,
        establishment_id="est_remove_one",
    )
    assert await _membership_role(
        db_session,
        user_id=target.id,
        establishment_id="est_remove_two",
    ) == "operator"


@pytest.mark.asyncio
async def test_tenant_admin_can_remove_own_membership_when_another_admin_remains(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="remove_self_admin",
        establishment_id="est_remove_self",
        role="admin",
    )
    other_admin = await _seed_user(
        db_session,
        user_id="remove_self_other_admin",
        establishment_id="est_remove_self",
        role="admin",
    )

    response = await client.delete(
        f"/api/v1/establishments/est_remove_self/users/{admin.id}",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    await db_session.refresh(admin)
    assert admin.default_establishment_id is None
    assert await db_session.get(User, admin.id) is not None
    assert not await _membership_exists(
        db_session,
        user_id=admin.id,
        establishment_id="est_remove_self",
    )
    assert await _membership_role(
        db_session,
        user_id=other_admin.id,
        establishment_id="est_remove_self",
    ) == "admin"


@pytest.mark.asyncio
async def test_removing_membership_clears_matching_default_establishment(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="remove_default_admin",
        establishment_id="est_remove_default",
        role="admin",
    )
    target = await _seed_user(
        db_session,
        user_id="remove_default_target",
        establishment_id="est_remove_default",
        role="viewer",
    )

    response = await client.delete(
        f"/api/v1/establishments/est_remove_default/users/{target.id}",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    await db_session.refresh(target)
    assert target.default_establishment_id is None


@pytest.mark.asyncio
async def test_last_tenant_admin_cannot_be_removed(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    admin = await _seed_user(
        db_session,
        user_id="remove_last_admin",
        establishment_id="est_remove_last_admin",
        role="admin",
    )
    await _seed_user(
        db_session,
        user_id="remove_last_operator",
        establishment_id="est_remove_last_admin",
        role="operator",
    )

    response = await client.delete(
        f"/api/v1/establishments/est_remove_last_admin/users/{admin.id}",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 409
    assert await _membership_role(
        db_session,
        user_id=admin.id,
        establishment_id="est_remove_last_admin",
    ) == "admin"
