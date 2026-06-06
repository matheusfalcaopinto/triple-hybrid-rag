#!/usr/bin/env python3
"""
Test the retrieve endpoint with SQL fallback.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncpg
from triple_hybrid_rag.config import get_settings
from triple_hybrid_rag.core.embedder import get_embedder
from triple_hybrid_rag.graph.sql_fallback import SQLGraphFallback

async def test_full_retrieval():
    """Test full graph-augmented retrieval with SQL fallback."""
    config = get_settings()
    
    print("=== Full Retrieval Test with SQL Fallback ===\n")
    
    # Connect to database
    pool = await asyncpg.create_pool(config.database_url, min_size=1, max_size=5)
    
    try:
        query = "Jingjing Huang neural network"
        print(f"Query: '{query}'")
        print(f"Graph enabled: {config.rag_graph_enabled}")
        
        # Step 1: Test SQL fallback graph search
        print("\n--- Graph Search (SQL Fallback) ---")
        fallback = SQLGraphFallback(pool)
        keywords = query.split()[:5]
        print(f"Keywords: {keywords}")
        
        graph_results = await fallback.search_by_keywords(
            keywords=keywords,
            tenant_id="default",
            limit=config.rag_graph_top_k,
        )
        
        print(f"Graph results: {len(graph_results)}")
        for i, r in enumerate(graph_results):
            print(f"\n  [{i+1}] chunk_id: {r.chunk_id}")
            print(f"      graph_score: {r.graph_score}")
            print(f"      text preview: {r.text[:100]}...")
        
        # Step 2: Raw SQL check
        print("\n--- Raw SQL Entity Check ---")
        async with pool.acquire() as conn:
            # Check if entities match
            for kw in keywords:
                pattern = f"%{kw}%"
                count = await conn.fetchval("""
                    SELECT COUNT(*) FROM rag_entities
                    WHERE name ILIKE $1 OR canonical_name ILIKE $1
                """, pattern)
                print(f"  Entities matching '{kw}': {count}")
                
            # Check mentions
            print("\n--- Entity Mentions ---")
            rows = await conn.fetch("""
                SELECT e.name, c.text, em.mention_text
                FROM rag_entity_mentions em
                JOIN rag_entities e ON e.id = em.entity_id
                JOIN rag_child_chunks c ON c.id = em.child_chunk_id
                LIMIT 3
            """)
            for row in rows:
                print(f"  - '{row['name']}' mentioned as '{row['mention_text']}'")
                print(f"    in chunk: {row['text'][:80]}...")
    
    finally:
        await pool.close()
        print("\n✓ Done")

if __name__ == "__main__":
    asyncio.run(test_full_retrieval())
