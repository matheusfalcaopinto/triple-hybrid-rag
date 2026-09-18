import asyncio
import logging
from unittest.mock import AsyncMock, patch

from triple_hybrid_rag.config import get_settings, reset_settings
from triple_hybrid_rag.rag import RAG
from triple_hybrid_rag.types import QueryPlan, SearchChannel, SearchResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def verify_switch():
    print("=== Verifying Graph Switch Logic ===")

    # 1. Test with Preference = TRUE (Default)
    print("\n[TEST 1] RAG_GRAPH_PREFER_SQL = True")
    reset_settings()
    settings = get_settings()
    settings.rag_graph_enabled = True
    settings.rag_graph_prefer_sql = True

    rag = RAG(settings)

    # Mock the internal components to verify which one is called
    rag.graph_client.search_by_keywords_graph = AsyncMock(return_value=[])

    # We need to mock sql_fallback inside _graph_search or mock the class
    # Since it's instantiated inside the method, we rely on checking call counts via patched import
    # But for a quick script, we can inspect logs or just debug manually.
    # Actually simpler: we can check the implementation behavior by mocking the SQL fallback class

    with patch("triple_hybrid_rag.rag.SQLGraphFallback") as mock_sql_class:
        mock_sql_instance = mock_sql_class.return_value
        mock_sql_instance.find_related_chunks = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id="sql_result", text="from_sql", source_channel=SearchChannel.GRAPH
                )
            ]
        )

        plan = QueryPlan(keywords=["test"])
        results = await rag._graph_search(plan, "default")

        print(f"Results: {len(results)}")
        if results and results[0].chunk_id == "sql_result":
            print("✓ SUCCESS: Used SQL Fallback as expected")
        else:
            print("✗ FAILURE: Did not use SQL Fallback")

        # Verify PuppyGraph was NOT called
        if rag.graph_client.search_by_keywords_graph.called:
            print("✗ FAILURE: PuppyGraph was called!")
        else:
            print("✓ SUCCESS: PuppyGraph was skipped")

    # 2. Test with Preference = FALSE
    print("\n[TEST 2] RAG_GRAPH_PREFER_SQL = False")
    settings.rag_graph_prefer_sql = False

    with patch("triple_hybrid_rag.rag.SQLGraphFallback") as mock_sql_class:
        mock_sql_instance = mock_sql_class.return_value
        mock_sql_instance.find_related_chunks = AsyncMock(return_value=[])

        rag.graph_client.search_by_keywords_graph = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id="puppy_result", text="from_puppy", source_channel=SearchChannel.GRAPH
                )
            ]
        )

        results = await rag._graph_search(plan, "default")

        print(f"Results: {len(results)}")
        if results and results[0].chunk_id == "puppy_result":
            print("✓ SUCCESS: Used PuppyGraph as expected")
        else:
            print("✗ FAILURE: Did not use PuppyGraph")

        if rag.graph_client.search_by_keywords_graph.called:
            print("✓ SUCCESS: PuppyGraph was called")
        else:
            print("✗ FAILURE: PuppyGraph was NOT called")

    # 3. Test Cypher Fallback (Always prefer PuppyGraph for Cypher)
    print("\n[TEST 3] Cypher Query (Should typically prefer PuppyGraph regardless of flag)")
    settings.rag_graph_prefer_sql = True  # Even if true

    plan_cypher = QueryPlan(cypher_query="MATCH (n) RETURN n")

    rag.graph_client.execute_query_plan_cypher = AsyncMock(
        return_value=[
            SearchResult(
                chunk_id="cypher_result", text="from_cypher", source_channel=SearchChannel.GRAPH
            )
        ]
    )

    results = await rag._graph_search(plan_cypher, "default")

    if results and results[0].chunk_id == "cypher_result":
        print("✓ SUCCESS: Used PuppyGraph for Cypher")
    else:
        print("✗ FAILURE: Did not use PuppyGraph for Cypher")


if __name__ == "__main__":
    asyncio.run(verify_switch())
