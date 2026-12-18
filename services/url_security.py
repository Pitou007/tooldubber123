"""URL security, SSRF protection, redirect hop validation, and bounded HTTP fetching."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urljoin, urlparse

import httpx

MAX_STORY_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MiB cap for HTML/text pages
MAX_REDIRECT_HOPS = 5

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)

_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")

_ALLOWED_TEXT_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/xml",
    "text/xml",
)


class UnsafeURLError(ValueError):
    """Raised when a URL fails HTTP/HTTPS or SSRF/private-network security checks."""


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return False
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_http_url(
    url: str,
    *,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> str:
    """Validate that `url` is public HTTP/HTTPS and does not target localhost/private nets."""
    clean = (url or "").strip()
    if not clean or any(ord(ch) < 32 for ch in clean):
        raise UnsafeURLError("Enter a valid public http:// or https:// URL.")

    parsed = urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise UnsafeURLError("Only http:// and https:// URLs are permitted.")

    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not permitted.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeURLError("URL hostname is missing.")

    if hostname in _BLOCKED_HOSTNAMES or any(
        hostname.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES
    ):
        raise UnsafeURLError(
            f"Blocked local or internal destination '{hostname}' (SSRF protection)."
        )

    if _is_blocked_ip(hostname):
        raise UnsafeURLError(
            f"Blocked private or loopback IP address '{hostname}' (SSRF protection)."
        )

    if dns_resolver is not None:
        resolved_ips = dns_resolver(hostname)
    else:
        try:
            infos = socket.getaddrinfo(hostname, None)
            resolved_ips = [str(item[4][0]) for item in infos if item[4]]
        except socket.gaierror:
            resolved_ips = []

    for ip in resolved_ips:
        if _is_blocked_ip(ip):
            raise UnsafeURLError(
                f"Hostname '{hostname}' resolves to private/loopback IP '{ip}' (SSRF protection)."
            )

    return clean


def fetch_public_text_page(
    url: str,
    *,
    timeout: float = 25.0,
    max_bytes: int = MAX_STORY_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECT_HOPS,
    http_client: httpx.Client | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> tuple[str, str, int, str]:
    """Fetch a public HTML/text page safely, validating every redirect hop & size limit.

    Returns ``(final_url, body_text, status_code, content_type)``.
    """
    current_url = validate_public_http_url(url, dns_resolver=dns_resolver)
    timeout_cfg = httpx.Timeout(connect=min(10.0, timeout), read=timeout, write=10.0, pool=10.0)
    headers = {
        "User-Agent": "HakzTool/1.0 (+authorized-story-reader)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=timeout_cfg,
        follow_redirects=False,
        headers=headers,
    )
    try:
        for hop in range(max_redirects + 1):
            validate_public_http_url(current_url, dns_resolver=dns_resolver)
            with client.stream("GET", current_url, follow_redirects=False) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = (response.headers.get("Location") or "").strip()
                    if not location:
                        raise RuntimeError(
                            f"Redirect (HTTP {response.status_code}) missing Location header."
                        )
                    if hop >= max_redirects:
                        raise RuntimeError(f"Exceeded maximum redirects ({max_redirects}).")
                    next_url = urljoin(current_url, location)
                    current_url = validate_public_http_url(
                        next_url, dns_resolver=dns_resolver
                    )
                    continue

                content_type = (response.headers.get("Content-Type") or "").lower().strip()
                mime_only = content_type.split(";", 1)[0].strip()

                if response.status_code < 400 and mime_only and mime_only not in _ALLOWED_TEXT_CONTENT_TYPES:
                    raise RuntimeError(
                        f"Unsupported content type '{mime_only}'. "
                        "Website extraction accepts HTML or plain text pages only (use Document Import for PDF/DOCX/EPUB)."
                    )

                raw_cl = response.headers.get("Content-Length")
                if raw_cl and raw_cl.isdigit() and int(raw_cl) > max_bytes:
                    raise RuntimeError(
                        f"Page exceeds maximum permitted size ({max_bytes // (1024 * 1024)} MB)."
                    )

                chunks: list[bytes] = []
                total_read = 0
                for chunk in response.iter_bytes(chunk_size=32768):
                    total_read += len(chunk)
                    if total_read > max_bytes:
                        raise RuntimeError(
                            f"Response exceeded maximum permitted size ({max_bytes // (1024 * 1024)} MB)."
                        )
                    chunks.append(chunk)

                raw_bytes = b"".join(chunks)
                encoding = response.encoding or "utf-8"
                try:
                    text = raw_bytes.decode(encoding, errors="replace")
                except LookupError:
                    text = raw_bytes.decode("utf-8", errors="replace")
                return current_url, text, response.status_code, mime_only

        raise RuntimeError(f"Exceeded maximum redirects ({max_redirects}).")
    finally:
        if owns_client:
            client.close()
