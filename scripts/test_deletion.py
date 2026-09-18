import asyncio
import uuid
from pathlib import Path

import httpx
from rich.console import Console

console = Console()
API_BASE = "https://localhost:8009/api"


async def test_deletion():
    # 1. Create a dummy file
    filename = f"test_del_{uuid.uuid4().hex[:8]}.txt"
    filepath = Path(filename)
    filepath.write_text("Cyberdyne Systems developed Skynet in California.")
    console.print(f"Created file: {filename}")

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

            result = resp.json().get("result", {})
            doc_id = result.get("document_id")
            console.print(f"Ingestion complete. Document ID: {doc_id}")

            # 4. Check Entities in Postgres
            resp = await client.get(f"{API_BASE}/database/stats")
            stats_before = resp.json()
            console.print(f"Stats BEFORE deletion: {stats_before}")

            # 5. Check PuppyGraph (via bolt script logic)
            # We assume if entities exist in Postgres, we should see them in PuppyGraph too.
            # But let's verify Postgres view first via stats.

            # 6. Delete Document
            console.print(f"Deleting document {doc_id}...")
            resp = await client.delete(f"{API_BASE}/database/documents/{doc_id}")
            if resp.status_code != 200:
                console.print(f"[red]Deletion failed: {resp.text}[/red]")
                return

            console.print("Deletion response:", resp.json())

            # 7. Check Entities in Postgres
            await asyncio.sleep(2)  # Allow async delete to settle if any
            resp = await client.get(f"{API_BASE}/database/stats")
            stats_after = resp.json()
            console.print(f"Stats AFTER deletion: {stats_after}")

            diff_entities = stats_before["entities"] - stats_after["entities"]
            console.print(f"Entities deleted: {diff_entities}")

            if diff_entities > 0:
                console.print("[green]Postgres deletion confirmed.[/green]")
            else:
                console.print("[red]Postgres deletion FAILED (entities persist).[/red]")

            # 8. Check PuppyGraph (Bolt) for Sync
            console.print("\nChecking PuppyGraph sync (waiting for refresh to complete)...")

            # Wait a bit for the async refresh to complete
            await asyncio.sleep(5)

            try:
                from neo4j import AsyncGraphDatabase

                driver = AsyncGraphDatabase.driver(
                    "bolt://localhost:7697", auth=("admin", "puppygraph123")
                )
                async with driver.session() as session:
                    # Get PuppyGraph counts
                    result = await session.run("MATCH (n:Entity) RETURN count(n) as count")
                    data = await result.data()
                    puppy_entities = data[0]["count"] if data else -1

                    result = await session.run("MATCH (n:Document) RETURN count(n) as count")
                    data = await result.data()
                    puppy_docs = data[0]["count"] if data else -1

                    console.print(
                        f"PuppyGraph - Entities: {puppy_entities}, Documents: {puppy_docs}"
                    )
                    console.print(
                        f"PostgreSQL - Entities: {stats_after['entities']}, Documents: {stats_after['documents']}"
                    )

                    if (
                        puppy_entities == stats_after["entities"]
                        and puppy_docs == stats_after["documents"]
                    ):
                        console.print("[green]✓ PuppyGraph is synced with PostgreSQL[/green]")
                    else:
                        console.print("[yellow]⚠ PuppyGraph may need more time to sync[/yellow]")
                        console.print(
                            "[dim]Run 'uv run python -c \"from triple_hybrid_rag.graph.refresh import trigger_puppygraph_refresh; import asyncio; asyncio.run(trigger_puppygraph_refresh())\"' to force refresh[/dim]"
                        )
                await driver.close()
            except Exception as e:
                console.print(f"[red]Failed to check PuppyGraph: {e}[/red]")

    finally:
        if filepath.exists():
            filepath.unlink()


if __name__ == "__main__":
    asyncio.run(test_deletion())
