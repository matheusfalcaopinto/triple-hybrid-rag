"""Image normalization helpers for ingestion and MCP delivery."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any, cast

IMAGE_TRANSFORM_VERSION = "image-artifact-v1"


@dataclass(frozen=True)
class ImageArtifact:
    """Encoded image bytes plus provenance for the deterministic transform."""

    data: bytes
    source_format: str
    encoded_format: str
    width: int
    height: int
    normalized: bool
    original_sha256: str
    artifact_sha256: str
    transform_version: str = IMAGE_TRANSFORM_VERSION

    @property
    def byte_count(self) -> int:
        return len(self.data)

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    def metadata(self) -> dict[str, Any]:
        """Return stable JSON metadata for storage or delivery payloads."""

        return {
            "image_format": self.source_format,
            "encoded_format": self.encoded_format,
            "width": self.width,
            "height": self.height,
            "pixel_count": self.pixel_count,
            "byte_count": self.byte_count,
            "normalized": self.normalized,
            "original_sha256": self.original_sha256,
            "artifact_sha256": self.artifact_sha256,
            "transform_version": self.transform_version,
        }


def normalize_image_bytes(
    image_data: bytes,
    *,
    source_format: str,
    max_pixels: int,
    max_edge: int,
    max_bytes: int,
) -> ImageArtifact:
    """Normalize image bytes for model inference without touching the original file."""

    try:
        from PIL import Image
    except ImportError as exc:
        if len(image_data) > max_bytes:
            raise ImportError(
                "Pillow is required to downscale or compress images that exceed the byte limit."
            ) from exc
        return _artifact(
            image_data,
            source_format=source_format,
            encoded_format=source_format,
            width=0,
            height=0,
            normalized=False,
            original=image_data,
        )

    with Image.open(io.BytesIO(image_data)) as image:
        _ensure_pixel_limit(*image.size, max_pixels=max_pixels)
        return normalize_pil_image(
            image.copy(),
            source_format=source_format,
            max_pixels=max_pixels,
            max_edge=max_edge,
            max_bytes=max_bytes,
            prefer_original=image_data,
        )


def normalize_pil_image(
    image: Any,
    *,
    source_format: str,
    max_pixels: int,
    max_edge: int,
    max_bytes: int,
    prefer_original: bytes | None = None,
) -> ImageArtifact:
    """Encode a PIL image into a bounded deterministic inference artifact."""

    width, height = (int(image.size[0]), int(image.size[1]))
    _ensure_pixel_limit(width, height, max_pixels=max_pixels)
    source_format = _canonical_format(source_format)
    original = prefer_original or b""
    normalized = False

    output = image
    max_current_edge = max(width, height)
    if max_current_edge > max_edge:
        scale = max_edge / max_current_edge
        output = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            _resample_filter(),
        )
        width, height = (int(output.size[0]), int(output.size[1]))
        normalized = True

    if (
        prefer_original is not None
        and source_format in {"PNG", "JPEG"}
        and not normalized
        and len(prefer_original) <= max_bytes
    ):
        return _artifact(
            prefer_original,
            source_format=source_format,
            encoded_format=source_format,
            width=width,
            height=height,
            normalized=False,
            original=prefer_original,
        )

    encoded, encoded_format, output = _encode_bounded_with_downscale(output, max_bytes=max_bytes)
    if encoded is None or encoded_format is None:
        raise ValueError(
            f"Image payload is too large for ingestion: could not encode within {max_bytes} bytes "
            f"after deterministic compression/downscaling."
        )

    return _artifact(
        encoded,
        source_format=source_format,
        encoded_format=encoded_format,
        width=int(output.size[0]),
        height=int(output.size[1]),
        normalized=normalized or encoded_format != source_format or prefer_original != encoded,
        original=original or encoded,
    )


def preview_image_bytes(
    image_data: bytes,
    *,
    source_format: str | None = None,
    max_bytes: int,
) -> ImageArtifact:
    """Build a bounded deterministic MCP preview from stored inference bytes."""

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required to create bounded MCP image previews.") from exc

    with Image.open(io.BytesIO(image_data)) as image:
        artifact = _bounded_preview(
            image.copy(),
            source_format=_canonical_format(source_format or image.format or "UNKNOWN"),
            original=image_data,
            max_bytes=max_bytes,
        )
    if artifact.byte_count > max_bytes:
        raise ValueError(
            f"MCP image preview is too large: {artifact.byte_count} bytes exceeds {max_bytes} bytes."
        )
    return artifact


def _bounded_preview(
    image: Any, *, source_format: str, original: bytes, max_bytes: int
) -> ImageArtifact:
    if len(original) <= max_bytes and source_format in {"PNG", "JPEG"}:
        return _artifact(
            original,
            source_format=source_format,
            encoded_format=source_format,
            width=int(image.size[0]),
            height=int(image.size[1]),
            normalized=False,
            original=original,
        )

    candidate = image
    for _ in range(16):
        encoded, encoded_format = _encode_bounded(candidate, max_bytes=max_bytes)
        if encoded is not None and encoded_format is not None:
            return _artifact(
                encoded,
                source_format=source_format,
                encoded_format=encoded_format,
                width=int(candidate.size[0]),
                height=int(candidate.size[1]),
                normalized=True,
                original=original,
            )
        width, height = candidate.size
        if width <= 1 and height <= 1:
            break
        candidate = candidate.resize(
            (max(1, int(width * 0.82)), max(1, int(height * 0.82))),
            _resample_filter(),
        )
    raise ValueError(f"MCP image preview is too large: could not encode within {max_bytes} bytes.")


def _encode_bounded(image: Any, *, max_bytes: int) -> tuple[bytes | None, str | None]:
    has_alpha = _has_alpha(image)
    if has_alpha:
        encoded = _encode_png(image)
        if len(encoded) <= max_bytes:
            return encoded, "PNG"
        return None, None

    png = _encode_png(image)
    if len(png) <= max_bytes:
        return png, "PNG"

    rgb = image.convert("RGB")
    for quality in (90, 82, 74, 66, 58, 50, 42, 35):
        jpeg = _encode_jpeg(rgb, quality=quality)
        if len(jpeg) <= max_bytes:
            return jpeg, "JPEG"
    return None, None


def _encode_bounded_with_downscale(
    image: Any, *, max_bytes: int
) -> tuple[bytes | None, str | None, Any]:
    candidate = image
    for _ in range(16):
        encoded, encoded_format = _encode_bounded(candidate, max_bytes=max_bytes)
        if encoded is not None and encoded_format is not None:
            return encoded, encoded_format, candidate
        width, height = candidate.size
        if width <= 1 and height <= 1:
            break
        candidate = candidate.resize(
            (max(1, int(width * 0.82)), max(1, int(height * 0.82))),
            _resample_filter(),
        )
    return None, None, candidate


def _encode_png(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _encode_jpeg(image: Any, *, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True, progressive=False)
    return buffer.getvalue()


def _artifact(
    data: bytes,
    *,
    source_format: str,
    encoded_format: str,
    width: int,
    height: int,
    normalized: bool,
    original: bytes,
) -> ImageArtifact:
    return ImageArtifact(
        data=data,
        source_format=source_format,
        encoded_format=_canonical_format(encoded_format),
        width=width,
        height=height,
        normalized=normalized,
        original_sha256=hashlib.sha256(original).hexdigest(),
        artifact_sha256=hashlib.sha256(data).hexdigest(),
    )


def _ensure_pixel_limit(width: int, height: int, *, max_pixels: int) -> None:
    pixels = width * height
    if pixels > max_pixels:
        raise ValueError(
            f"Image resolution is too large for ingestion: {pixels} pixels exceeds {max_pixels} pixels."
        )


def _canonical_format(value: str) -> str:
    normalized = str(value or "UNKNOWN").upper()
    return "JPEG" if normalized == "JPG" else normalized


def _has_alpha(image: Any) -> bool:
    if image.mode in {"RGBA", "LA"}:
        return True
    if image.mode == "P":
        return "transparency" in getattr(image, "info", {})
    return False


def _resample_filter() -> Any:
    from PIL import Image

    resampling = getattr(Image, "Resampling", None)
    if resampling is not None:
        return resampling.LANCZOS
    return cast(Any, Image).LANCZOS
