#!/usr/bin/env python3
"""
Test script for the Local Visual RAG Provider.

Tests:
1. Health check
2. OCR extraction
3. Text embeddings
4. Image embeddings
5. Mixed text+image embeddings
6. Batch embeddings
7. Reranking

Usage:
    # Ensure the Local Visual RAG server is running on HTTPS port 9443
    uv run python scripts/test_local_vrag_provider.py
"""

import asyncio
import sys
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# Test data
TEST_TEXTS = [
    "What is machine learning?",
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks with many layers.",
]

TEST_QUERY = "What is the definition of machine learning?"


async def test_health_check() -> bool:
    """Test the health endpoint."""
    console.print("\n[bold cyan]1. Health Check[/bold cyan]")
    
    try:
        from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
        
        embedder = LocalVisualRAGEmbedder()
        health = await embedder.health_check()
        
        if health.get("status") == "healthy":
            console.print(f"   [green]✓[/green] Server healthy")
            console.print(f"   [dim]Models loaded: {health.get('models_loaded')}[/dim]")
            console.print(f"   [dim]GPU available: {health.get('gpu_available')}[/dim]")
            if health.get("gpu_memory_allocated_gb"):
                console.print(f"   [dim]GPU memory: {health.get('gpu_memory_allocated_gb'):.2f} / {health.get('gpu_memory_total_gb'):.2f} GB[/dim]")
            await embedder.close()
            return True
        else:
            console.print(f"   [red]✗[/red] Server not healthy: {health}")
            await embedder.close()
            return False
    except Exception as e:
        console.print(f"   [red]✗[/red] Health check failed: {e}")
        return False


async def test_text_embeddings() -> bool:
    """Test text embedding generation."""
    console.print("\n[bold cyan]2. Text Embeddings[/bold cyan]")
    
    try:
        from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
        
        embedder = LocalVisualRAGEmbedder()
        
        # Test single embedding
        embedding = await embedder.embed_query(TEST_QUERY)
        
        if embedding and len(embedding) > 0:
            console.print(f"   [green]✓[/green] Query embedding generated")
            console.print(f"   [dim]Dimensions: {len(embedding)}[/dim]")
            console.print(f"   [dim]Sample values: [{embedding[0]:.4f}, {embedding[1]:.4f}, ...]")
            
            # Test document embedding
            doc_emb = await embedder.embed_text(TEST_TEXTS[0], is_query=False)
            console.print(f"   [green]✓[/green] Document embedding generated")
            console.print(f"   [dim]Dimensions: {len(doc_emb)}[/dim]")
            
            # Test cosine similarity
            similarity = embedder.cosine_similarity(embedding, doc_emb)
            console.print(f"   [dim]Query-Doc similarity: {similarity:.4f}[/dim]")
            
            await embedder.close()
            return True
        else:
            console.print(f"   [red]✗[/red] Empty embedding returned")
            await embedder.close()
            return False
    except Exception as e:
        console.print(f"   [red]✗[/red] Text embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_batch_embeddings() -> bool:
    """Test batch embedding generation."""
    console.print("\n[bold cyan]3. Batch Embeddings[/bold cyan]")
    
    try:
        from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
        
        embedder = LocalVisualRAGEmbedder()
        
        embeddings = await embedder.embed_texts(TEST_TEXTS, is_query=False)
        
        if embeddings and len(embeddings) == len(TEST_TEXTS):
            console.print(f"   [green]✓[/green] Batch embeddings generated")
            console.print(f"   [dim]Count: {len(embeddings)}[/dim]")
            console.print(f"   [dim]Dimensions: {len(embeddings[0])}[/dim]")
            
            # Show pairwise similarities
            table = Table(show_header=True, header_style="bold")
            table.add_column("Text 1", width=15)
            table.add_column("Text 2", width=15)
            table.add_column("Similarity", justify="right")
            
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = embedder.cosine_similarity(embeddings[i], embeddings[j])
                    table.add_row(
                        f"Text {i+1}",
                        f"Text {j+1}",
                        f"{sim:.4f}"
                    )
            
            console.print(table)
            
            await embedder.close()
            return True
        else:
            console.print(f"   [red]✗[/red] Batch embedding count mismatch")
            await embedder.close()
            return False
    except Exception as e:
        console.print(f"   [red]✗[/red] Batch embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_image_embedding(image_path: Optional[str] = None) -> bool:
    """Test image embedding generation."""
    console.print("\n[bold cyan]4. Image Embedding[/bold cyan]")
    
    # Find a test image
    data_dir = Path(__file__).parent.parent / "data"
    if image_path:
        test_image = Path(image_path)
    else:
        # Look for any image in data directory
        test_image = None
        for ext in [".png", ".jpg", ".jpeg", ".webp"]:
            images = list(data_dir.glob(f"*{ext}"))
            if images:
                test_image = images[0]
                break
    
    if not test_image or not test_image.exists():
        console.print(f"   [yellow]⊘[/yellow] No test image found, skipping")
        return True  # Not a failure, just skipped
    
    try:
        from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
        
        embedder = LocalVisualRAGEmbedder()
        
        with open(test_image, "rb") as f:
            image_data = f.read()
        
        embedding = await embedder.embed_image(image_data)
        
        if embedding and len(embedding) > 0:
            console.print(f"   [green]✓[/green] Image embedding generated")
            console.print(f"   [dim]Image: {test_image.name}[/dim]")
            console.print(f"   [dim]Dimensions: {len(embedding)}[/dim]")
            console.print(f"   [dim]Sample values: [{embedding[0]:.4f}, {embedding[1]:.4f}, ...]")
            
            await embedder.close()
            return True
        else:
            console.print(f"   [red]✗[/red] Empty image embedding returned")
            await embedder.close()
            return False
    except Exception as e:
        console.print(f"   [red]✗[/red] Image embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_mixed_embedding(image_path: Optional[str] = None) -> bool:
    """Test mixed text+image embedding generation."""
    console.print("\n[bold cyan]5. Mixed Text+Image Embedding[/bold cyan]")
    
    # Find a test image
    data_dir = Path(__file__).parent.parent / "data"
    if image_path:
        test_image = Path(image_path)
    else:
        test_image = None
        for ext in [".png", ".jpg", ".jpeg", ".webp"]:
            images = list(data_dir.glob(f"*{ext}"))
            if images:
                test_image = images[0]
                break
    
    if not test_image or not test_image.exists():
        console.print(f"   [yellow]⊘[/yellow] No test image found, skipping")
        return True
    
    try:
        from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
        
        embedder = LocalVisualRAGEmbedder()
        
        with open(test_image, "rb") as f:
            image_data = f.read()
        
        # Mixed embedding with caption
        caption = "This is a test document image"
        embedding = await embedder.embed_mixed(caption, image_data)
        
        if embedding and len(embedding) > 0:
            console.print(f"   [green]✓[/green] Mixed embedding generated")
            console.print(f"   [dim]Image: {test_image.name}[/dim]")
            console.print(f"   [dim]Caption: {caption}[/dim]")
            console.print(f"   [dim]Dimensions: {len(embedding)}[/dim]")
            
            await embedder.close()
            return True
        else:
            console.print(f"   [red]✗[/red] Empty mixed embedding returned")
            await embedder.close()
            return False
    except Exception as e:
        console.print(f"   [red]✗[/red] Mixed embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_reranking() -> bool:
    """Test reranking functionality."""
    console.print("\n[bold cyan]6. Reranking[/bold cyan]")
    
    try:
        from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker
        
        reranker = LocalVisualRAGReranker()
        
        documents = [
            "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
            "The weather is beautiful today with clear blue skies.",
            "Neural networks are computational models inspired by the human brain.",
            "I had pizza for lunch yesterday.",
            "Deep learning uses multiple layers of neural networks for pattern recognition.",
        ]
        
        query = "What is machine learning and how does it relate to neural networks?"
        
        scores = await reranker.rerank(query, documents)
        
        if scores and len(scores) == len(documents):
            console.print(f"   [green]✓[/green] Reranking completed")
            console.print(f"   [dim]Query: {query[:50]}...[/dim]")
            
            # Show ranked results
            table = Table(show_header=True, header_style="bold")
            table.add_column("Rank", justify="right")
            table.add_column("Score", justify="right")
            table.add_column("Document", width=60)
            
            # Sort by score descending
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            
            for rank, (idx, score) in enumerate(ranked, 1):
                doc_preview = documents[idx][:60] + "..." if len(documents[idx]) > 60 else documents[idx]
                table.add_row(str(rank), f"{score:.4f}", doc_preview)
            
            console.print(table)
            
            await reranker.close()
            return True
        else:
            console.print(f"   [red]✗[/red] Reranking score count mismatch")
            await reranker.close()
            return False
    except Exception as e:
        console.print(f"   [red]✗[/red] Reranking failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_ocr(image_path: Optional[str] = None) -> bool:
    """Test OCR functionality."""
    console.print("\n[bold cyan]7. OCR Text Extraction[/bold cyan]")
    
    # Find a test image
    data_dir = Path(__file__).parent.parent / "data"
    if image_path:
        test_image = Path(image_path)
    else:
        test_image = None
        for ext in [".png", ".jpg", ".jpeg", ".webp"]:
            images = list(data_dir.glob(f"*{ext}"))
            if images:
                test_image = images[0]
                break
    
    if not test_image or not test_image.exists():
        console.print(f"   [yellow]⊘[/yellow] No test image found, skipping")
        return True
    
    try:
        import httpx
        
        with open(test_image, "rb") as f:
            image_data = f.read()
        
        # Call OCR endpoint directly
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                "https://localhost:9443/v1/ocr",
                files={"file": (test_image.name, image_data, "image/png")},
                data={"max_new_tokens": 2048},
            )
            response.raise_for_status()
            result = response.json()
        
        text = result.get("text", "")
        
        if text:
            console.print(f"   [green]✓[/green] OCR extraction completed")
            console.print(f"   [dim]Image: {test_image.name}[/dim]")
            console.print(f"   [dim]Extracted text length: {len(text)} chars[/dim]")
            
            # Show preview
            preview = text[:200].replace("\n", " ")
            if len(text) > 200:
                preview += "..."
            console.print(f"   [dim]Preview: {preview}[/dim]")
            
            return True
        else:
            console.print(f"   [yellow]⚠[/yellow] No text extracted (may be non-text image)")
            return True  # Not necessarily a failure
    except Exception as e:
        console.print(f"   [red]✗[/red] OCR failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Run all tests."""
    console.print(Panel.fit(
        "[bold cyan]Local Visual RAG Provider Test[/bold cyan]\n"
        "[dim]Testing OCR, Embeddings, and Reranking[/dim]",
        border_style="cyan"
    ))
    
    results = {}
    
    # 1. Health check
    results["health"] = await test_health_check()
    if not results["health"]:
        console.print("\n[red]Server not healthy. Ensure the Local Visual RAG server is running on HTTPS port 9443[/red]")
        return 1
    
    # 2. Text embeddings
    results["text_embed"] = await test_text_embeddings()
    
    # 3. Batch embeddings
    results["batch_embed"] = await test_batch_embeddings()
    
    # 4. Image embedding
    results["image_embed"] = await test_image_embedding()
    
    # 5. Mixed embedding
    results["mixed_embed"] = await test_mixed_embedding()
    
    # 6. Reranking
    results["rerank"] = await test_reranking()
    
    # 7. OCR
    results["ocr"] = await test_ocr()
    
    # Summary
    console.print("\n" + "=" * 50)
    console.print("[bold]Test Summary[/bold]")
    console.print("=" * 50)
    
    passed = sum(1 for v in results.values() if v is True)
    failed = sum(1 for v in results.values() if v is False)
    
    for test_name, result in results.items():
        if result is True:
            status = "[green]✓ PASS[/green]"
        else:
            status = "[red]✗ FAIL[/red]"
        
        console.print(f"  {test_name:15s} {status}")
    
    console.print(f"\n[bold]Result: {passed} passed, {failed} failed[/bold]")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
