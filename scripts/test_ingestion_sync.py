import asyncio
import uuid
from pathlib import Path

import httpx
from rich.console import Console

console = Console()
API_BASE = "https://localhost:8009/api"


async def test_ingestion_sync():
    # 1. Create a dummy file with unique content
    unique_term = f"FluxCapacitor_{uuid.uuid4().hex[:6]}"
    filename = f"test_sync_{uuid.uuid4().hex[:6]}.txt"
    filepath = Path(filename)
    filepath.write_text(f"Dr. Emmett Brown invented the {unique_term} in 1955.")
    console.print(f"Created file: {filename} with Entity: {unique_term}")

    try:
        async with httpx.AsyncClient(verify=False, timeout=60.0) as client:
            # 2. Upload
            console.print("Uploading...")
            with open(filepath, "rb") as f:
                resp = await client.post(
                    f"{API_BASE}/ingest/upload", files={"file": (filename, f, "text/plain")}
                )
            job_id = resp.json()["job_id"]

            # 3. Wait for ingestion
            console.print(f"Waiting for job {job_id}...")
            while True:
                resp = await client.get(f"{API_BASE}/ingest/status/{job_id}")
                status = resp.json()["status"]
                if status == "completed":
                    break
                if status == "failed":
                    console.print("[red]Ingestion failed[/red]")
                    return
                await asyncio.sleep(1)

            console.print("Ingestion complete.")

            # 4. Check Postgres Stats (Confirm data exists)
            resp = await client.get(f"{API_BASE}/database/stats")
            stats = resp.json()
            console.print(f"Postgres Stats: {stats}")

            # 5. Check PuppyGraph immediately
            console.print("\nChecking PuppyGraph (Bolt)...")
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver("bolt://localhost:7697", auth=("admin", "puppygraph123"))
            try:
                with driver.session() as session:
                    # Search for the specific unique entity
                    query = f"MATCH (n:Entity) WHERE n.name CONTAINS '{unique_term}' RETURN n"
                    result = session.run(query)
                    record = result.single()

                    if record:
                        console.print(
                            f"[green]✓ Found entity '{unique_term}' in PuppyGraph![/green]"
                        )
                    else:
                        console.print(
                            f"[red]✗ Entity '{unique_term}' NOT found in PuppyGraph.[/red]"
                        )

                    # Also count total
                    result = session.run("MATCH (n:Entity) RETURN count(n) as count")
                    count = result.single()["count"]
                    console.print(f"Total Entities in Graph: {count}")

            finally:
                driver.close()

    finally:
        if filepath.exists():
            filepath.unlink()


if __name__ == "__main__":
    asyncio.run(test_ingestion_sync())
