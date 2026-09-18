"""
Local Visual RAG OCR Module

OCR using the Local Visual RAG API (LightOnOCR):
- Multipart form-data API at /v1/ocr endpoint
- Gundam Tiling for large images (configurable)
- Async processing with retry logic
- Table detection and preservation

This replaces the deprecated Qwen/DeepSeek OCR implementations.
"""

import asyncio
import io
import logging
import math
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from importlib.resources import files
from typing import Any

import httpx

from triple_hybrid_rag.config import (
    RAGConfig,
    get_settings,
    normalize_local_vrag_api_base,
    should_verify_tls_for_url,
)

logger = logging.getLogger(__name__)


def _explicit_config_value(config: RAGConfig, field_name: str) -> str | None:
    fields_set: set[str] = set(getattr(config, "model_fields_set", set()))
    if field_name not in fields_set:
        return None
    value = getattr(config, field_name, None)
    if value is None:
        return None
    value_text = str(value).strip()
    return value_text or None


def _local_vrag_service_base(value: str) -> str:
    base = normalize_local_vrag_api_base(value).rstrip("/")
    while base.endswith("/v1"):
        base = base.removesuffix("/v1").rstrip("/")
    return base


@dataclass
class OCRResult:
    """Result of OCR processing."""

    text: str
    confidence: float  # 0.0 to 1.0
    has_tables: bool
    tables: list[str]  # Markdown tables extracted
    mode_used: str
    error: str | None = None
    retry_count: int = 0
    metadata: dict[str, Any] | None = field(default_factory=dict)
    # Gundam Tiling metadata
    tiles_processed: int = 0
    tile_confidences: list[float] = field(default_factory=list)
    latency_ms: float = 0.0

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class LocalVisualRAGOCR:
    """
    OCR processor using Local Visual RAG API (LightOnOCR).

    Features:
    - Uses /v1/ocr endpoint with multipart form-data
    - Gundam Tiling for high-resolution images
    - Configurable tile size, overlap, and max tiles
    - Fuzzy merge for overlapping tile regions

    Example:
        ocr = LocalVisualRAGOCR()
        result = await ocr.process_image(image_bytes)
        print(result.text)
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        expected_models: frozenset[str] | None = None,
    ):
        """
        Initialize the Local Visual RAG OCR processor.

        Args:
            config: RAG configuration with OCR settings
        """
        self.config = config or get_settings()
        fallback_base = getattr(self.config, "local_vrag_api_base", "https://localhost:9443")
        api_base = _explicit_config_value(self.config, "rag_ocr_api_base")
        if api_base is None:
            api_base = str(fallback_base or "https://localhost:9443")
        self.api_base = _local_vrag_service_base(api_base)
        self.timeout = self.config.local_vrag_timeout
        self.verify_tls = should_verify_tls_for_url(self.api_base)
        self.model = self.config.rag_ocr_model
        self.expected_models = expected_models

        # Gundam Tiling configuration
        self.tiling_enabled = self.config.rag_gundam_tiling_enabled
        self.tile_size = self.config.rag_gundam_tile_size
        self.overlap = self.config.rag_gundam_overlap
        self.min_image_size = self.config.rag_gundam_min_image_size
        self.max_tiles = self.config.rag_gundam_max_tiles
        self.merge_strategy = self.config.rag_gundam_merge_strategy
        self.fuzzy_threshold = self.config.rag_gundam_fuzzy_threshold

        # Metrics tracking
        self._total_pages = 0
        self._total_retries = 0
        self._total_latency = 0.0

    async def health_check(self) -> dict[str, Any]:
        """Verify the OCR endpoint can read a packaged synthetic text image."""
        try:
            image = files("triple_hybrid_rag.resources").joinpath("ocr_readiness.png").read_bytes()
            result = await self._call_ocr(image, max_tokens=32)
            if result.error:
                raise RuntimeError(result.error)
            if not result.text.strip():
                raise RuntimeError("ocr_readiness_empty_text")
            return {
                "status": "ready",
                "ready": True,
                "inference": {
                    "ok": True,
                    "operation": "ocr",
                    "text_length": len(result.text),
                },
            }
        except Exception as exc:
            logger.error("Local Visual RAG OCR readiness failed: %s", exc)
            return {
                "status": "unhealthy",
                "ready": False,
                "error": str(exc),
                "inference": {"ok": False, "operation": "ocr"},
            }

    async def process_image(
        self,
        image_data: bytes,
        max_tokens: int = 2048,
    ) -> OCRResult:
        """
        Process an image with OCR.

        Uses Gundam Tiling for large images if enabled.

        Args:
            image_data: Raw image bytes (PNG, JPEG, etc.)
            max_tokens: Maximum tokens to generate

        Returns:
            OCRResult with extracted text and confidence
        """
        start_time = time.perf_counter()

        # Check if Gundam Tiling should be used
        if self.tiling_enabled and self._should_tile(image_data):
            result = await self._process_with_tiling(image_data, max_tokens)
        else:
            result = await self._call_ocr(image_data, max_tokens)

        result.latency_ms = (time.perf_counter() - start_time) * 1000
        self._total_pages += 1
        self._total_latency += result.latency_ms

        return result

    async def _call_ocr(
        self,
        image_data: bytes,
        max_tokens: int = 2048,
    ) -> OCRResult:
        """
        Call the /v1/ocr endpoint.

        Uses multipart form-data format as validated in test scripts.
        """
        retry_count = 0
        max_retries = 3

        while retry_count < max_retries:
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, verify=self.verify_tls
                ) as client:
                    response = await client.post(
                        f"{self.api_base}/v1/ocr",
                        files={"file": ("image.png", image_data, "image/png")},
                        data={"max_new_tokens": str(max_tokens), "model": self.model},
                    )
                    response.raise_for_status()
                    result = response.json()

                if not isinstance(result, dict):
                    raise ValueError("Local Visual RAG OCR response was not a JSON object")
                if result.get("error") or result.get("status") in {"error", "failed"}:
                    raise ValueError(
                        f"Local Visual RAG OCR response reported an error for model {self.model!r}"
                    )
                text = result.get("text")
                if not isinstance(text, str):
                    raise ValueError(
                        f"Local Visual RAG OCR response for model {self.model!r} "
                        "must include a text string"
                    )
                if self.expected_models and result.get("model") not in self.expected_models:
                    raise ValueError("Local Visual RAG OCR response model is missing or mismatched")

                # LightOn emits generated Markdown image references for figures.
                # The bytes are preserved by ingestion; these are not recognized text
                # or resolvable source images, and must not poison quality validation.
                placeholders_removed = 0
                if self.model in {"lightonai/LightOnOCR-2-1B", "ocr_lighton", "lighton-ocr"}:
                    text, placeholders_removed = re.subn(
                        r"!\[(?:image)?\]\(image_\d+\.(?:png|jpe?g|webp)\)",
                        "",
                        text,
                        flags=re.IGNORECASE,
                    )
                    text = text.strip()

                # Estimate confidence based on text quality
                confidence = self._estimate_confidence(text)

                # Extract tables if present
                tables = self._extract_tables(text)
                metadata = {"api": "local_vrag", "max_tokens": max_tokens, "model": self.model}
                if isinstance(result.get("model"), str):
                    metadata["response_model"] = result["model"]
                if placeholders_removed:
                    metadata["image_placeholders_removed"] = placeholders_removed

                return OCRResult(
                    text=text,
                    confidence=confidence,
                    has_tables=len(tables) > 0,
                    tables=tables,
                    mode_used="local_vrag",
                    retry_count=retry_count,
                    metadata=metadata,
                )

            except httpx.TimeoutException:
                retry_count += 1
                self._total_retries += 1
                logger.warning(f"OCR timeout, retry {retry_count}/{max_retries}")
                if retry_count >= max_retries:
                    return OCRResult(
                        text="",
                        confidence=0.0,
                        has_tables=False,
                        tables=[],
                        mode_used="local_vrag",
                        error="OCR timeout after retries",
                        retry_count=retry_count,
                    )
                await asyncio.sleep(1.0 * retry_count)

            except httpx.HTTPStatusError as e:
                logger.error(
                    "OCR HTTP error for model %r: HTTP %s",
                    self.model,
                    e.response.status_code,
                )
                return OCRResult(
                    text="",
                    confidence=0.0,
                    has_tables=False,
                    tables=[],
                    mode_used="local_vrag",
                    error=(
                        "Local Visual RAG OCR request failed for "
                        f"model {self.model!r}: HTTP {e.response.status_code}"
                    ),
                    retry_count=retry_count,
                )

            except Exception as e:
                logger.error(f"OCR error: {e}")
                return OCRResult(
                    text="",
                    confidence=0.0,
                    has_tables=False,
                    tables=[],
                    mode_used="local_vrag",
                    error=str(e),
                    retry_count=retry_count,
                )

        # Should not reach here
        return OCRResult(
            text="",
            confidence=0.0,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
            error="Unexpected error",
            retry_count=retry_count,
        )

    def _should_tile(self, image_data: bytes) -> bool:
        """
        Determine if Gundam Tiling should be used for this image.

        Checks image dimensions against min_image_size threshold.
        """
        try:
            from PIL import Image

            image = Image.open(io.BytesIO(image_data))
            width, height = image.size

            return max(width, height) >= self.min_image_size
        except Exception as e:
            logger.debug(f"Could not check image size for Gundam Tiling: {e}")
            return False

    def _calculate_tiles(
        self,
        width: int,
        height: int,
    ) -> list[tuple[int, int, int, int]]:
        """
        Calculate tile coordinates with overlap.

        Args:
            width: Image width in pixels
            height: Image height in pixels

        Returns:
            List of (x1, y1, x2, y2) tile coordinates
        """
        step = self.tile_size - self.overlap
        tiles = []

        # Calculate grid
        cols = math.ceil(width / step) if step > 0 else 1
        rows = math.ceil(height / step) if step > 0 else 1

        # Limit total tiles
        if cols * rows > self.max_tiles:
            scale = math.sqrt((cols * rows) / self.max_tiles)
            step = int(step * scale)
            cols = math.ceil(width / step) if step > 0 else 1
            rows = math.ceil(height / step) if step > 0 else 1

        for row in range(rows):
            for col in range(cols):
                x1 = col * step
                y1 = row * step
                x2 = min(x1 + self.tile_size, width)
                y2 = min(y1 + self.tile_size, height)

                # Adjust start if we're at the edge
                if x2 == width and x2 - x1 < self.tile_size:
                    x1 = max(0, width - self.tile_size)
                if y2 == height and y2 - y1 < self.tile_size:
                    y1 = max(0, height - self.tile_size)

                tiles.append((x1, y1, x2, y2))

        # Deduplicate overlapping tiles
        seen = set()
        unique_tiles = []
        for tile in tiles:
            if tile not in seen:
                seen.add(tile)
                unique_tiles.append(tile)

        return unique_tiles[: self.max_tiles]

    async def _process_with_tiling(
        self,
        image_data: bytes,
        max_tokens: int = 2048,
    ) -> OCRResult:
        """
        Process image using Gundam Tiling strategy.

        1. Split image into overlapping tiles
        2. OCR each tile concurrently
        3. Merge results using configured strategy
        """
        try:
            from PIL import Image

            image = Image.open(io.BytesIO(image_data))
            width, height = image.size

            # Calculate tiles
            tiles = self._calculate_tiles(width, height)
            logger.info(f"Gundam Tiling: processing {len(tiles)} tiles for {width}x{height} image")

            if len(tiles) <= 1:
                # Single tile, just do normal OCR
                return await self._call_ocr(image_data, max_tokens)

            # Extract tile images
            tile_images = []
            for x1, y1, x2, y2 in tiles:
                tile_img = image.crop((x1, y1, x2, y2))
                buf = io.BytesIO()
                tile_img.save(buf, format="PNG")
                tile_images.append(buf.getvalue())

            # Process tiles concurrently
            semaphore = asyncio.Semaphore(4)  # Limit concurrency

            async def process_tile(tile_data: bytes, tile_idx: int) -> tuple[int, OCRResult]:
                async with semaphore:
                    result = await self._call_ocr(tile_data, max_tokens)
                    return tile_idx, result

            tasks = [process_tile(tile_data, idx) for idx, tile_data in enumerate(tile_images)]
            tile_results = await asyncio.gather(*tasks)

            # Sort by tile index to maintain reading order
            tile_results = sorted(tile_results, key=lambda x: x[0])

            # Merge results
            return self._merge_tile_results(
                [r for _, r in tile_results],
                tiles,
                width,
                height,
            )

        except ImportError:
            logger.warning("PIL not available, falling back to normal OCR")
            return await self._call_ocr(image_data, max_tokens)
        except Exception as e:
            logger.error(f"Gundam Tiling failed: {e}, falling back to normal OCR")
            return await self._call_ocr(image_data, max_tokens)

    def _merge_tile_results(
        self,
        results: list[OCRResult],
        tiles: list[tuple[int, int, int, int]],
        width: int,
        height: int,
    ) -> OCRResult:
        """
        Merge OCR results from multiple tiles.

        Uses the configured merge strategy:
        - "concat": Simple concatenation with newlines
        - "fuzzy": Fuzzy matching to deduplicate overlap regions
        - "vote": Confidence-weighted voting for overlap regions
        """
        if not results:
            return OCRResult(
                text="",
                confidence=0.0,
                has_tables=False,
                tables=[],
                mode_used="local_vrag_gundam",
                error="No tile results",
            )

        failed_tiles = [index for index, result in enumerate(results) if result.error]
        if failed_tiles:
            return OCRResult(
                text="",
                confidence=0.0,
                has_tables=False,
                tables=[],
                mode_used="local_vrag_gundam",
                error="OCR tile failed",
                tiles_processed=len(results),
                tile_confidences=[result.confidence for result in results],
                retry_count=sum(result.retry_count for result in results),
                metadata={"failed_tiles": failed_tiles},
            )

        provenance: dict[str, str] = {}
        mismatched_provenance = []
        for key in ("api", "model", "response_model", "backend"):
            values = [(result.metadata or {}).get(key) for result in results]
            if all(value is None for value in values):
                continue
            first = values[0]
            if not isinstance(first, str) or not first or any(value != first for value in values):
                mismatched_provenance.append(key)
            else:
                provenance[key] = first
        if mismatched_provenance:
            return OCRResult(
                text="",
                confidence=0.0,
                has_tables=False,
                tables=[],
                mode_used="local_vrag_gundam",
                error="OCR tile provenance mismatch",
                tiles_processed=len(results),
                tile_confidences=[result.confidence for result in results],
                retry_count=sum(result.retry_count for result in results),
                metadata={"mismatched_provenance": mismatched_provenance},
            )

        if self.merge_strategy == "concat":
            merged_text = self._merge_concat(results)
        elif self.merge_strategy == "vote":
            merged_text = self._merge_vote(results)
        else:  # Default to fuzzy
            merged_text = self._merge_fuzzy(results)

        # Calculate aggregate confidence
        confidences = [r.confidence for r in results if r.confidence > 0]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        total_retries = sum(r.retry_count for r in results)

        # Collect tables from all tiles
        all_tables = []
        for r in results:
            all_tables.extend(r.tables)

        return OCRResult(
            text=merged_text,
            confidence=avg_confidence,
            has_tables=len(all_tables) > 0,
            tables=all_tables,
            mode_used="local_vrag_gundam",
            tiles_processed=len(results),
            tile_confidences=[r.confidence for r in results],
            retry_count=total_retries,
            metadata={
                **provenance,
                "gundam_tiles": len(tiles),
                "image_size": f"{width}x{height}",
                "merge_strategy": self.merge_strategy,
            },
        )

    def _merge_concat(self, results: list[OCRResult]) -> str:
        """Simple concatenation of tile texts."""
        texts = [r.text.strip() for r in results if r.text.strip()]
        return "\n\n".join(texts)

    def _merge_fuzzy(self, results: list[OCRResult]) -> str:
        """
        Fuzzy merge: Remove duplicate lines that appear in overlapping regions.

        Uses similarity threshold to detect and deduplicate repeated text
        from adjacent tiles' overlap zones.
        """
        if len(results) <= 1:
            return results[0].text if results else ""

        merged_lines: list[str] = []

        for result in results:
            lines = result.text.strip().split("\n")

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Check if this line is similar to any recent line
                is_duplicate = False
                for existing in merged_lines[-10:]:  # Check last 10 lines
                    similarity = SequenceMatcher(None, line, existing).ratio()
                    if similarity >= self.fuzzy_threshold:
                        is_duplicate = True
                        break

                if not is_duplicate:
                    merged_lines.append(line)

        return "\n".join(merged_lines)

    def _merge_vote(self, results: list[OCRResult]) -> str:
        """
        Confidence-weighted voting for overlap regions.

        For lines that appear in multiple tiles' overlap zones,
        use the version from the higher-confidence tile.
        """
        if len(results) <= 1:
            return results[0].text if results else ""

        # Collect all lines with their confidence scores
        line_scores: dict[str, tuple[str, float]] = {}

        for result in results:
            lines = result.text.strip().split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                normalized = line.lower()

                # Check for similar existing lines
                best_match = None
                best_similarity = 0.0

                for existing_norm in line_scores:
                    similarity = SequenceMatcher(None, normalized, existing_norm).ratio()
                    if similarity >= self.fuzzy_threshold and similarity > best_similarity:
                        best_match = existing_norm
                        best_similarity = similarity

                if best_match:
                    # Update if this version has higher confidence
                    _, existing_conf = line_scores[best_match]
                    if result.confidence > existing_conf:
                        del line_scores[best_match]
                        line_scores[normalized] = (line, result.confidence)
                else:
                    line_scores[normalized] = (line, result.confidence)

        return "\n".join(orig for orig, _ in line_scores.values())

    def _estimate_confidence(self, text: str) -> float:
        """Estimate OCR confidence from text quality heuristics."""
        if not text or len(text.strip()) < 10:
            return 0.1

        total_chars = len(text)

        # Count "good" characters
        good_chars = sum(1 for c in text if c.isalnum() or c in " .,;:!?-\n\t")
        good_ratio = good_chars / total_chars if total_chars > 0 else 0

        # Check for garbled text
        special_chars = sum(1 for c in text if not c.isalnum() and c not in " .,;:!?-\n\t")
        special_ratio = special_chars / total_chars if total_chars > 0 else 0

        # Base confidence
        confidence = good_ratio * 0.8 + (1 - special_ratio) * 0.2

        # Adjust for text length
        if total_chars < 50:
            confidence *= 0.7
        elif total_chars < 100:
            confidence *= 0.85

        return min(max(confidence, 0.0), 1.0)

    def _extract_tables(self, text: str) -> list[str]:
        """Extract Markdown tables from OCR text."""
        tables = []
        lines = text.split("\n")

        table_lines = []
        in_table = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                in_table = True
                table_lines.append(stripped)
            elif in_table:
                if len(table_lines) >= 2:
                    tables.append("\n".join(table_lines))
                table_lines = []
                in_table = False

        # Handle table at end of text
        if table_lines and len(table_lines) >= 2:
            tables.append("\n".join(table_lines))

        return tables

    async def process_batch(
        self,
        images: list[bytes],
        max_concurrent: int = 4,
    ) -> list[OCRResult]:
        """
        Process multiple images concurrently.

        Args:
            images: List of image data bytes
            max_concurrent: Maximum concurrent OCR requests

        Returns:
            List of OCRResult for each image
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_with_limit(image_data: bytes) -> OCRResult:
            async with semaphore:
                return await self.process_image(image_data)

        tasks = [process_with_limit(img) for img in images]
        return await asyncio.gather(*tasks)

    def get_metrics(self) -> dict[str, Any]:
        """Return current metrics."""
        avg_latency = self._total_latency / self._total_pages if self._total_pages > 0 else 0.0
        return {
            "total_pages": self._total_pages,
            "total_retries": self._total_retries,
            "avg_latency_ms": avg_latency,
        }


def get_ocr_processor(config: RAGConfig | None = None) -> LocalVisualRAGOCR:
    """
    Factory function to get the OCR processor.

    Returns:
        LocalVisualRAGOCR instance configured from settings
    """
    return LocalVisualRAGOCR(config)
