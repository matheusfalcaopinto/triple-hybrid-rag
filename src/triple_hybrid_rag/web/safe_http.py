"""Bounded SSRF-safe HTTP fetch helpers for browser-assisted web ingestion."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse, urlunparse

import aiohttp
from aiohttp.abc import AbstractResolver, ResolveResult

UNSAFE_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "metadata",
        "metadata.google.internal",
        "169.254.169.254",
        "instance-data",
    }
)
DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_REDIRECTS = 5


@dataclass(frozen=True)
class SafeHttpResponse:
    url: str
    status: int
    headers: dict[str, str]
    body: bytes


def is_unsafe_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    normalized = host.rstrip(".").lower()
    try:
        return ipaddress.ip_address(normalized)
    except ValueError:
        pass
    try:
        return ipaddress.ip_address(socket.inet_ntoa(socket.inet_aton(normalized)))
    except OSError:
        return None


def normalize_fetch_url(url: str, *, allowed_netlocs: tuple[str, ...] = ()) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Web fetch requires http or https, got: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("Web fetch URL must not include credentials")

    host = parsed.hostname
    if not host:
        raise ValueError("Web fetch URL must include a hostname")

    host = host.rstrip(".").lower()
    netloc = parsed.netloc.rstrip(".").lower()
    allowed_netloc_set = _allowed_netloc_set(allowed_netlocs)
    if netloc not in allowed_netloc_set:
        if host in UNSAFE_HOSTNAMES or host.endswith(".localhost"):
            raise ValueError(f"Web fetch host is blocked by SSRF policy: {host!r}")

        address = _parse_ip_literal(host)
        if address is not None and is_unsafe_ip(address):
            raise ValueError(f"Web fetch host resolves to a blocked address range: {host!r}")

    return urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", parsed.query, ""))


async def validate_fetch_dns(url: str, *, allowed_netlocs: tuple[str, ...] = ()) -> None:
    await resolve_safe_addresses(url, allowed_netlocs=allowed_netlocs)


async def resolve_safe_addresses(
    url: str, *, allowed_netlocs: tuple[str, ...] = ()
) -> list[tuple[str, socket.AddressFamily]]:
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise ValueError("Web fetch URL must include a hostname")
    netloc = parsed.netloc.rstrip(".").lower()
    allowed = netloc in _allowed_netloc_set(allowed_netlocs)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    literal_address = _parse_ip_literal(host)
    if literal_address is not None:
        if not allowed and is_unsafe_ip(literal_address):
            raise ValueError(f"Web fetch host resolves to a blocked address range: {host!r}")
        family = socket.AF_INET6 if literal_address.version == 6 else socket.AF_INET
        return [(str(literal_address), family)]

    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses: list[tuple[str, socket.AddressFamily]] = []
    for family, _socktype, _proto, _canonname, sockaddr in infos:
        if not sockaddr:
            continue
        raw_address = str(sockaddr[0])
        address = ipaddress.ip_address(raw_address)
        if not allowed and is_unsafe_ip(address):
            raise ValueError(f"Web fetch host resolves to a blocked address range: {host!r}")
        addresses.append((raw_address, socket.AddressFamily(family)))
    if not addresses:
        raise ValueError(f"Web fetch host did not resolve: {host!r}")
    return addresses


async def fetch_url(
    url: str,
    *,
    allowed_netlocs: tuple[str, ...] = (),
    timeout_ms: int = 30000,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    headers: Mapping[str, str] | None = None,
) -> SafeHttpResponse:
    current_url = normalize_fetch_url(url, allowed_netlocs=allowed_netlocs)
    for redirect_count in range(max_redirects + 1):
        response = await _fetch_once(
            current_url,
            allowed_netlocs=allowed_netlocs,
            timeout_ms=timeout_ms,
            max_bytes=max_bytes,
            headers=headers if redirect_count == 0 else None,
        )
        location = response.headers.get("location")
        if response.status not in {301, 302, 303, 307, 308} or not location:
            return response
        if redirect_count >= max_redirects:
            raise ValueError("Web fetch exceeded redirect limit")
        current_url = normalize_fetch_url(
            urljoin(response.url, location), allowed_netlocs=allowed_netlocs
        )
    raise ValueError("Web fetch exceeded redirect limit")


async def _fetch_once(
    url: str,
    *,
    allowed_netlocs: tuple[str, ...],
    timeout_ms: int,
    max_bytes: int,
    headers: Mapping[str, str] | None = None,
) -> SafeHttpResponse:
    normalized = normalize_fetch_url(url, allowed_netlocs=allowed_netlocs)
    addresses = await resolve_safe_addresses(normalized, allowed_netlocs=allowed_netlocs)
    parsed = urlparse(normalized)
    assert parsed.hostname is not None
    resolver = _PinnedResolver(host=parsed.hostname, addresses=addresses)
    timeout = aiohttp.ClientTimeout(total=max(timeout_ms / 1000, 0.001))
    connector = aiohttp.TCPConnector(resolver=resolver, ttl_dns_cache=0, use_dns_cache=False)
    request_headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.1",
        "Accept-Encoding": "gzip, deflate, br, identity",
        "User-Agent": "triple-hybrid-rag-web-fetcher/1.0",
    }
    if headers:
        request_headers.update({str(key): str(value) for key, value in headers.items()})
    async with aiohttp.ClientSession(
        connector=connector,
        connector_owner=True,
        timeout=timeout,
        trust_env=False,
        auto_decompress=True,
    ) as session:
        async with session.get(
            normalized, allow_redirects=False, headers=request_headers
        ) as response:
            body = await _read_bounded(response, max_bytes=max_bytes)
            return SafeHttpResponse(
                url=str(response.url),
                status=int(response.status),
                headers={str(key).lower(): str(value) for key, value in response.headers.items()},
                body=body,
            )


async def _read_bounded(response: aiohttp.ClientResponse, *, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(65536):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("Web fetch response exceeds byte limit")
        chunks.append(bytes(chunk))
    return b"".join(chunks)


class _PinnedResolver(AbstractResolver):
    def __init__(self, *, host: str, addresses: Sequence[tuple[str, socket.AddressFamily]]) -> None:
        self._host = host.rstrip(".").lower()
        self._addresses = tuple(addresses)

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[ResolveResult]:
        requested_host = host.rstrip(".").lower()
        if requested_host != self._host:
            raise OSError("Pinned resolver refused unexpected host")
        records: list[ResolveResult] = []
        for address, address_family in self._addresses:
            if family not in {socket.AF_UNSPEC, address_family}:
                continue
            records.append(
                {
                    "hostname": host,
                    "host": address,
                    "port": port,
                    "family": int(address_family),
                    "proto": 0,
                    "flags": socket.AI_NUMERICHOST,
                }
            )
        if not records:
            raise OSError("Pinned resolver has no address for requested family")
        return records

    async def close(self) -> None:
        return None


def _allowed_netloc_set(allowed_netlocs: tuple[str, ...]) -> set[str]:
    return {item.rstrip(".").lower() for item in allowed_netlocs}


__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "SafeHttpResponse",
    "UNSAFE_HOSTNAMES",
    "fetch_url",
    "is_unsafe_ip",
    "normalize_fetch_url",
    "resolve_safe_addresses",
    "validate_fetch_dns",
]
