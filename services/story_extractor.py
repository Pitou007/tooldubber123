"""Authorized public web story extractor with SSRF protection, ad removal & no bypass."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from core.models import Segment
from services.document_importer import split_story_to_segments
from services.url_security import MAX_STORY_RESPONSE_BYTES, fetch_public_text_page

_BLOCKED_SIGNATURES = (
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "verify you are human",
    "please enable cookies and reload",
    "subscribe to continue reading",
    "members-only content",
    "sign in to continue reading",
    "paywall",
    "access denied",
)

_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "ins",
)

_NOISE_ATTR_RE = re.compile(
    r"(?:^|[-_\s])(nav|navbar|menu|sidebar|footer|header|advert|ads|ad-slot|adbox|"
    r"banner|promo|breadcrumb|comment|comments|cookie|popup|modal|share|social)(?:$|[-_\s])",
    re.IGNORECASE,
)


class StoryExtractionError(RuntimeError):
    """Raised when a story cannot be extracted or is gated/restricted."""


@dataclass(slots=True)
class ExtractedStory:
    """Extracted clean story text and generated narration segments."""

    url: str
    title: str
    raw_text: str
    segments: list[Segment]


def _clean_html_for_story(html: str) -> tuple[str, str]:
    """Strip navigation, ads, popups, scripts, and extract `(title, clean_html)`."""
    soup = BeautifulSoup(html, "html.parser")
    title = (
        soup.title.string.strip()
        if soup.title is not None and soup.title.string
        else ""
    )

    for tag in soup(list(_NOISE_TAGS)):
        tag.decompose()

    # Remove ad/nav/comment/popup containers without touching primary article/main elements.
    for el in list(soup.find_all(True)):
        if not isinstance(el, Tag) or el.name in ("html", "body", "main", "article", "h1", "h2", "p"):
            continue
        classes = " ".join(el.get("class") or [])
        el_id = str(el.get("id") or "")
        role = str(el.get("role") or "")
        if role.lower() in ("navigation", "banner", "complementary", "contentinfo"):
            el.decompose()
            continue
        if _NOISE_ATTR_RE.search(classes) or _NOISE_ATTR_RE.search(el_id):
            # Do not accidentally drop the main article wrapper if it has sub-classes.
            if el.find(["article", "main"]) is None:
                el.decompose()

    return title, str(soup)


def extract_story_from_url(
    url: str,
    timeout: float = 25.0,
    *,
    max_bytes: int = MAX_STORY_RESPONSE_BYTES,
    http_client: httpx.Client | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> ExtractedStory:
    """Fetch and extract readable story text from a permitted public webpage."""
    try:
        final_url, body_text, status_code, mime_type = fetch_public_text_page(
            url,
            timeout=timeout,
            max_bytes=max_bytes,
            http_client=http_client,
            dns_resolver=dns_resolver,
        )
    except ValueError as exc:
        raise StoryExtractionError(str(exc)) from exc
    except httpx.TimeoutException as exc:
        raise StoryExtractionError(f"Timed out waiting for website response: {exc}") from exc
    except httpx.RequestError as exc:
        raise StoryExtractionError(f"Failed to fetch URL: {exc}") from exc
    except Exception as exc:
        raise StoryExtractionError(str(exc)) from exc

    if status_code in (401, 402, 403, 407, 451):
        raise StoryExtractionError(
            f"Access restricted by website (HTTP {status_code}). "
            "Hakz Tool only extracts publicly accessible, authorized pages and will not bypass login, DRM, or paywalls."
        )
    if status_code >= 400:
        raise StoryExtractionError(f"Website returned HTTP {status_code} for '{final_url}'.")

    raw_body = (body_text or "").strip()
    lower_body = raw_body.lower()
    if any(sig in lower_body for sig in _BLOCKED_SIGNATURES) and len(raw_body) < 35000:
        raise StoryExtractionError(
            "Target page appears gated by CAPTCHA, paywall, or login verification. "
            "Hakz Tool does not bypass website access restrictions."
        )

    parsed_domain = urlparse(final_url).netloc
    looks_like_html = raw_body.lstrip().lower().startswith(
        ("<html", "<!doctype", "<head", "<body", "<article", "<main", "<div")
    )
    if mime_type == "text/plain" and not looks_like_html:
        title = parsed_domain
        extracted_text = raw_body
    else:
        title, cleaned_html = _clean_html_for_story(raw_body)
        title = title or parsed_domain
        extracted_text = ""

        try:
            import trafilatura

            extracted_text = (
                trafilatura.extract(
                    cleaned_html,
                    include_comments=False,
                    include_tables=False,
                    favor_precision=True,
                )
                or ""
            ).strip()
        except Exception:
            extracted_text = ""

        if not extracted_text:
            soup = BeautifulSoup(cleaned_html, "html.parser")
            container = soup.find("article") or soup.find("main") or soup.body or soup
            paragraphs = [
                p.get_text(" ", strip=True)
                for p in container.find_all(["p", "h1", "h2", "h3", "blockquote"])
                if p.get_text(strip=True)
            ]
            extracted_text = "\n\n".join(paragraphs).strip()

    if not extracted_text:
        raise StoryExtractionError("Could not extract readable story text from this webpage.")

    segments = split_story_to_segments(extracted_text)
    return ExtractedStory(
        url=final_url,
        title=title,
        raw_text=extracted_text,
        segments=segments,
    )
