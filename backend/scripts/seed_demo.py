"""Seed the configured backend database with controlled demo data."""

from __future__ import annotations

import asyncio

from control_plane.db.session import close_db, init_db, session_context
from control_plane.demo.seed import seed_demo_database


async def _main() -> None:
    await init_db()
    try:
        async with session_context() as session:
            result = await seed_demo_database(session)
        print(f"Demo tenant: {result.establishment_id}")
        print(f"Admin login: {result.admin_email}")
        print(f"Admin password: {result.admin_password}")
        print(f"Agent: {result.agent_id}")
        print(f"Campaign: {result.campaign_id}")
    finally:
        await close_db()


if __name__ == "__main__":
    asyncio.run(_main())
