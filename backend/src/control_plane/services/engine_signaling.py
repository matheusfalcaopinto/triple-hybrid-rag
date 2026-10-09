"""Pin credential-bearing WebSocket signaling to the configured engine origin."""

from urllib.parse import SplitResult, urljoin, urlsplit, urlunsplit

from websockets.asyncio.client import connect


def _origin(parsed: SplitResult) -> tuple[bool, str, int]:
    if parsed.scheme not in {"http", "https", "ws", "wss"} or not parsed.hostname:
        raise ValueError("invalid signaling origin")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("signaling userinfo is forbidden")
    secure = parsed.scheme in {"https", "wss"}
    port = parsed.port if parsed.port is not None else (443 if secure else 80)
    if port < 1:
        raise ValueError("invalid signaling port")
    return secure, parsed.hostname.encode("idna").decode("ascii").lower(), port


def engine_signaling_ws_url(signaling_url: str, base_url: str | None) -> str | None:
    """Resolve an engine URL without widening the service bearer's destination.

    Relative paths use the existing base-path URL joining, including dot-segment
    resolution. The boundary is the origin, not a path subtree; absolute paths
    on that origin are allowed too. HTTP/WS and HTTPS/WSS are transport equivalents,
    not permission to change TLS or port. Always emit the configured authority.
    """
    if not signaling_url or not base_url:
        return None
    for value in (signaling_url, base_url):
        # urlsplit silently strips some controls; reject them before parsing.
        if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value):
            return None
        if "\\" in value or "#" in value:
            return None
    try:
        base = urlsplit(base_url)
        if base.scheme not in {"http", "https"} or base.query:
            return None
        base_origin = _origin(base)
        supplied = urlsplit(signaling_url)
        if signaling_url.startswith("//"):
            return None
        if supplied.scheme:
            target = supplied
        else:
            target = urlsplit(urljoin(base_url.rstrip("/") + "/", signaling_url.lstrip("/")))
        if _origin(target) != base_origin:
            return None
        return urlunsplit(target._replace(
            scheme="wss" if base_origin[0] else "ws", netloc=base.netloc,
        ))
    except (ValueError, UnicodeError):
        return None


class EngineSignalingConnection(connect):
    """Never replay service headers at a redirect, even to the same origin.

    websockets 15.0.1 reuses additional_headers after process_redirect returns
    a URL. Returning the original handshake exception instead rejects the 3xx
    before another connection is opened. Keep the loopback route regressions
    when upgrading the library: this is a narrow library extension hook.
    """

    def process_redirect(self, exc: Exception) -> Exception:
        return exc
