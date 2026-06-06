#!/usr/bin/env python3
"""
Test SQL fallback for graph search (when PuppyGraph is unavailable).
This tests the direct SQL path using PostgreSQL.
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncpg
from triple_hybrid_rag.graph.sql_fallback import SQLGraphFallback

async def test_sql_fallback():
    """Test SQL fallback graph search."""
    
    # Database connection (from .env)
    database_url = "postgresql://postgres:postgres@localhost:54332/rag_db"
    
    print(f"Connecting to PostgreSQL...")
    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=5)
    
    try:
        # Verify we have data
        async with pool.acquire() as conn:
            entities = await conn.fetchval("SELECT COUNT(*) FROM rag_entities")
            relations = await conn.fetchval("SELECT COUNT(*) FROM rag_relations")
            mentions = await conn.fetchval("SELECT COUNT(*) FROM rag_entity_mentions")
            chunks = await conn.fetchval("SELECT COUNT(*) FROM rag_child_chunks")
            
            print(f"\n=== Database Stats ===")
            print(f"Entities: {entities}")
            print(f"Relations: {relations}")
            print(f"Entity Mentions: {mentions}")
            print(f"Child Chunks: {chunks}")
            
            # List some entities
            print(f"\n=== Sample Entities ===")
            entity_rows = await conn.fetch("SELECT id, name, entity_type FROM rag_entities LIMIT 5")
            for row in entity_rows:
                print(f"  - {row['name']} ({row['entity_type']})")
            
            # Check mentions structure
            print(f"\n=== Sample Mentions ===")
            mention_rows = await conn.fetch("""
                SELECT em.entity_id, em.child_chunk_id, em.mention_text, e.name as entity_name
                FROM rag_entity_mentions em
                JOIN rag_entities e ON e.id = em.entity_id
                LIMIT 5
            """)
            for row in mention_rows:
                print(f"  - Entity '{row['entity_name']}' mentioned as '{row['mention_text']}'")
                print(f"    → chunk: {row['child_chunk_id']}")
        
        # Test SQL fallback search
        fallback = SQLGraphFallback(pool)
        
        print(f"\n=== Testing Graph Search via SQL Fallback ===")
        
        # Try to find chunks via keyword search
        keywords = ["Jingjing", "Huang"]
        print(f"\nSearching for keywords: {keywords}")
        results = await fallback.search_by_keywords(
            keywords=keywords,
            tenant_id="default",
            limit=10
        )
        
        if results:
            print(f"✓ Found {len(results)} results!")
            for i, r in enumerate(results):
                print(f"\n  Result {i+1}:")
                print(f"    chunk_id: {r.chunk_id}")
                print(f"    graph_score: {r.graph_score}")
                print(f"    text: {r.text[:100]}..." if len(r.text) > 100 else f"    text: {r.text}")
        else:
            print("✗ No results found!")
            
        # Try with different keywords
        print(f"\n--- Trying find_related_chunks ---")
        results2 = await fallback.find_related_chunks(
            keywords=["neural", "network"],
            tenant_id="default",
            limit=10
        )
        print(f"Results for 'neural network': {len(results2)}")
        
    finally:
        await pool.close()
        print("\n✓ Connection closed")

if __name__ == "__main__":
    asyncio.run(test_sql_fallback())
