"""Verify the configured backend database controlled demo data."""

from __future__ import annotations

import asyncio
import json
import sys

from control_plane.db.session import close_db, init_db, session_context
from control_plane.demo.verify import verify_demo_database


async def _main() -> int:
    await init_db()
    try:
        async with session_context() as session:
            result = await verify_demo_database(session)
        print(
            json.dumps(
                {
                    "ok": result.ok,
                    "checks": result.checks,
                    "counts": result.counts,
                    "analytics": result.analytics,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if result.ok else 1
    finally:
        await close_db()


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
