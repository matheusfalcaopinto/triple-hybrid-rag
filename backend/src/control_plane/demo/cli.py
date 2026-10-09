"""CLI for controlled demo/smoketest seed data."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from typing import Any

from control_plane.db.session import close_db, init_db, session_context
from control_plane.demo.seed import seed_demo_database, verify_demo_database


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed or verify demo smoketest data.")
    parser.add_argument("command", choices=("seed", "verify"), help="Action to execute.")
    parser.add_argument(
        "--database-url",
        help="Override DATABASE_URL for this run. Defaults to control-plane settings.",
    )
    args = parser.parse_args()
    result = asyncio.run(_run(args.command, database_url=args.database_url))
    print(json.dumps(result, indent=2, sort_keys=True))


async def _run(command: str, *, database_url: str | None) -> dict[str, Any]:
    await init_db(database_url)
    try:
        async with session_context() as session:
            if command == "seed":
                seed_result = await seed_demo_database(session)
                verification = await verify_demo_database(session)
                return {"seeded": True, "result": asdict(seed_result), "verification": verification}
            return await verify_demo_database(session)
    finally:
        await close_db()


if __name__ == "__main__":
    main()
