"""Gemini API batch translation helper for Khmer dubbing (Phase 3)."""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from core.models import Segment, SegmentStatus

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
FALLBACK_GEMINI_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash",
)
DEFAULT_BATCH_SIZE = 15
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 1.5
DEFAULT_REQUEST_TIMEOUT = 90.0
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def get_default_prompt_path() -> Path:
    """Resolve prompts/translate.txt in source mode and PyInstaller builds."""
    if getattr(sys, "frozen", False):
        exe_prompt = Path(sys.executable).resolve().parent / "prompts" / "translate.txt"
        if exe_prompt.is_file():
            return exe_prompt
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass) / "prompts" / "translate.txt"
    return Path(__file__).resolve().parent.parent / "prompts" / "translate.txt"


DEFAULT_PROMPT_PATH = get_default_prompt_path()

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


class TranslationError(RuntimeError):
    """Raised when Gemini batch translation fails."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(slots=True)
class TranslationResult:
    """Summary returned after translating all batches."""

    segments: list[Segment]
    translated_count: int
    failed_count: int
    errors: list[str]


def load_translation_prompt(prompt_path: Path | str | None = None) -> str:
    """Load the editable translation system prompt from prompts/translate.txt."""
    path = Path(prompt_path) if prompt_path is not None else get_default_prompt_path()
    if not path.is_file():
        raise TranslationError(
            f"Translation prompt file not found: {path}",
            retryable=False,
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise TranslationError(
            f"Translation prompt file is empty: {path}",
            retryable=False,
        )
    return text


def chunk_segments(
    segments: list[Segment], batch_size: int = DEFAULT_BATCH_SIZE
) -> list[list[Segment]]:
    """Split segments into consecutive batches while preserving order."""
    size = max(1, int(batch_size))
    return [segments[i : i + size] for i in range(0, len(segments), size)]


def _build_batch_user_prompt(
    batch: list[Segment], source_language: str = "Auto Detect"
) -> str:
    """Build the structured batch request listing id, duration, and original text."""
    items = []
    for seg in batch:
        duration_sec = round(max(0.1, seg.end_seconds - seg.start_seconds), 2)
        items.append(
            {
                "id": seg.index,
                "duration_sec": duration_sec,
                "text": seg.original_text.strip(),
            }
        )

    return (
        f"Source language: {source_language}\n"
        "Target language: Khmer (km)\n"
        f"Translate all {len(items)} numbered segments below into natural, conversational spoken Khmer.\n"
        "Keep each Khmer line short enough to be spoken comfortably within its `duration_sec`.\n"
        "Keep exact numbering (`id`). Do NOT merge, split, skip, or drop any segment.\n"
        'Return a JSON array of objects with exact keys `"id"` (integer) and `"khmer"` (string).\n\n'
        f"Segments:\n{json.dumps(items, ensure_ascii=False, indent=2)}"
    )


def _build_gemini_payload(
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    """Construct the Gemini generateContent JSON request body."""
    return {
        "systemInstruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "id": {"type": "INTEGER"},
                        "khmer": {"type": "STRING"},
                    },
                    "required": ["id", "khmer"],
                },
            },
        },
    }


def _extract_gemini_error_message(response: httpx.Response) -> str:
    """Extract a readable error description from a failed Gemini HTTP response."""
    try:
        data = response.json()
        err = data.get("error", {}) if isinstance(data, dict) else {}
        msg = err.get("message")
        status = err.get("status")
        if msg and status:
            return f"HTTP {response.status_code} ({status}): {msg}"
        if msg:
            return f"HTTP {response.status_code}: {msg}"
    except Exception:
        pass
    body = response.text.strip()
    if len(body) > 300:
        body = body[:300] + "..."
    return f"HTTP {response.status_code}: {body or response.reason_phrase}"


def _extract_response_text(response_data: dict[str, Any]) -> str:
    """Extract non-thought text parts from a Gemini generateContent JSON payload."""
    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        prompt_feedback = response_data.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            raise TranslationError(
                f"Gemini blocked the translation request: {prompt_feedback['blockReason']}",
                retryable=False,
            )
        raise TranslationError("Gemini API returned no candidates.", retryable=True)

    candidate = candidates[0]
    if not isinstance(candidate, dict):
        raise TranslationError("Gemini API returned an invalid candidate.", retryable=True)

    content = candidate.get("content", {})
    parts = content.get("parts", []) if isinstance(content, dict) else []
    text_chunks = [
        str(part.get("text", ""))
        for part in parts
        if isinstance(part, dict) and not part.get("thought", False) and "text" in part
    ]
    combined = "".join(text_chunks).strip()
    if not combined:
        finish_reason = candidate.get("finishReason", "UNKNOWN")
        raise TranslationError(
            f"Gemini API returned empty text (finishReason={finish_reason}).",
            retryable=True,
        )
    return combined


def _parse_batch_translations(
    raw_text: str,
    batch: list[Segment],
) -> dict[int, str]:
    """Parse and strictly validate 1-to-1 numbered Khmer translations for a batch."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise TranslationError(
            f"Gemini returned invalid JSON for batch: {exc}",
            retryable=True,
        ) from exc

    if isinstance(parsed, dict):
        for key in ("translations", "segments", "items", "results"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break

    if not isinstance(parsed, list):
        raise TranslationError(
            "Gemini response JSON must be a list of {id, khmer} objects.",
            retryable=True,
        )

    expected_ids = [seg.index for seg in batch]
    expected_set = set(expected_ids)
    by_id: dict[int, str] = {}

    for entry in parsed:
        if not isinstance(entry, dict):
            raise TranslationError(
                "Gemini response contained a non-object translation entry.",
                retryable=True,
            )
        raw_id = entry.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            try:
                raw_id = int(str(raw_id).strip())
            except (TypeError, ValueError) as exc:
                raise TranslationError(
                    f"Invalid segment id in Gemini response: {entry.get('id')!r}",
                    retryable=True,
                ) from exc

        if raw_id not in expected_set:
            continue
        if raw_id in by_id:
            raise TranslationError(
                f"Duplicate segment id {raw_id} in Gemini response.",
                retryable=True,
            )

        khmer_text = str(entry.get("khmer", "") or "").strip()
        by_id[raw_id] = khmer_text

    missing_ids = [seg_id for seg_id in expected_ids if seg_id not in by_id]
    if missing_ids:
        raise TranslationError(
            f"Gemini dropped or merged segment(s): missing id(s) {missing_ids}.",
            retryable=True,
        )

    empty_ids = [
        seg.index
        for seg in batch
        if seg.original_text.strip() and not by_id.get(seg.index, "").strip()
    ]
    if empty_ids:
        raise TranslationError(
            f"Gemini returned empty translation(s) for id(s) {empty_ids}.",
            retryable=True,
        )

    return by_id


def _parse_retry_after(response: httpx.Response) -> float | None:
    """Parse numeric Retry-After header seconds when provided by the API."""
    header = response.headers.get("Retry-After")
    if not header:
        return None
    try:
        seconds = float(header.strip())
        return min(30.0, max(0.5, seconds))
    except ValueError:
        return None


def _sleep_with_cancel(
    seconds: float,
    is_cancelled: Callable[[], bool] | None,
    sleep_fn: Callable[[float], None],
) -> bool:
    """Sleep in short slices so cancellation stops retry backoff immediately."""
    if seconds <= 0:
        return bool(is_cancelled and is_cancelled())
    if sleep_fn is not time.sleep:
        sleep_fn(seconds)
        return bool(is_cancelled and is_cancelled())

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if is_cancelled is not None and is_cancelled():
            return True
        sleep_fn(min(0.1, max(0.0, deadline - time.monotonic())))
    return bool(is_cancelled and is_cancelled())


def _call_gemini_batch(
    client: httpx.Client,
    api_key: str,
    model: str,
    system_prompt: str,
    batch: list[Segment],
    source_language: str,
) -> tuple[dict[int, str], float | None]:
    """Send one batch request to Gemini API and return parsed translations."""
    url = f"{GEMINI_API_BASE_URL}/{model}:generateContent"
    payload = _build_gemini_payload(
        system_prompt=system_prompt,
        user_prompt=_build_batch_user_prompt(batch, source_language=source_language),
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    try:
        response = client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise TranslationError(f"Gemini API request timed out: {exc}", retryable=True) from exc
    except httpx.RequestError as exc:
        raise TranslationError(f"Network error calling Gemini API: {exc}", retryable=True) from exc

    if response.status_code >= 400:
        message = _extract_gemini_error_message(response)
        retryable = response.status_code in _RETRYABLE_STATUS_CODES
        retry_after = _parse_retry_after(response) if retryable else None
        err = TranslationError(
            message,
            retryable=retryable,
            status_code=response.status_code,
        )
        setattr(err, "retry_after", retry_after)
        raise err

    try:
        data = response.json()
    except ValueError as exc:
        raise TranslationError(f"Invalid JSON envelope from Gemini API: {exc}", retryable=True) from exc

    raw_text = _extract_response_text(data)
    return _parse_batch_translations(raw_text, batch), None


def translate_segments(
    segments: list[Segment],
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    source_language: str = "Auto Detect",
    prompt_path: Path | str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    on_batch_updated: Callable[[list[Segment]], None] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    http_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> TranslationResult:
    """Translate all segments to conversational Khmer in numbered batches with retries."""
    clean_key = api_key.strip()
    if not clean_key:
        raise TranslationError(
            "Gemini API key is missing. Enter your API key in Settings.",
            retryable=False,
        )

    if not segments:
        return TranslationResult(segments=[], translated_count=0, failed_count=0, errors=[])

    clean_model = model.strip() or DEFAULT_GEMINI_MODEL
    active_model = clean_model
    fallback_candidates = [
        m for m in FALLBACK_GEMINI_MODELS if m != clean_model
    ]
    system_prompt = load_translation_prompt(prompt_path)
    batches = chunk_segments(segments, batch_size=batch_size)
    total_batches = len(batches)

    if on_log is not None:
        on_log(
            "INFO",
            (
                f"Starting Khmer translation via Gemini '{clean_model}': "
                f"{len(segments)} segment(s) in {total_batches} batch(es)."
            ),
        )

    updated_segments: list[Segment] = []
    translated_count = 0
    failed_count = 0
    errors: list[str] = []
    max_attempts = max(1, int(max_retries) + 1)

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=request_timeout)
    try:
        for batch_num, batch in enumerate(batches, start=1):
            if is_cancelled is not None and is_cancelled():
                break

            start_id = batch[0].index
            end_id = batch[-1].index
            batch_range = f"#{start_id}-#{end_id}" if start_id != end_id else f"#{start_id}"

            if on_progress is not None:
                pct = int(((batch_num - 1) / total_batches) * 100)
                on_progress(
                    pct,
                    f"Translating batch {batch_num}/{total_batches} ({batch_range})...",
                )

            # If every segment in this batch has blank text, skip API call.
            if all(not seg.original_text.strip() for seg in batch):
                passthrough = [
                    replace(seg, khmer_text="", status=SegmentStatus.TRANSLATED)
                    for seg in batch
                ]
                updated_segments.extend(passthrough)
                translated_count += len(passthrough)
                if on_batch_updated is not None:
                    on_batch_updated(passthrough)
                continue

            translations: dict[int, str] | None = None
            last_error: TranslationError | None = None

            for attempt in range(1, max_attempts + 1):
                if is_cancelled is not None and is_cancelled():
                    break
                try:
                    translations, _ = _call_gemini_batch(
                        client=client,
                        api_key=clean_key,
                        model=active_model,
                        system_prompt=system_prompt,
                        batch=batch,
                        source_language=source_language,
                    )
                    break
                except Exception as exc:
                    last_error = (
                        exc
                        if isinstance(exc, TranslationError)
                        else TranslationError(str(exc), retryable=True)
                    )
                    if not last_error.retryable or attempt >= max_attempts:
                        break
                    retry_after = getattr(last_error, "retry_after", None)
                    delay = (
                        float(retry_after)
                        if retry_after is not None
                        else retry_base_delay * (2 ** (attempt - 1))
                    )
                    if on_log is not None:
                        on_log(
                            "WARN",
                            (
                                f"Batch {batch_num}/{total_batches} ({batch_range}) "
                                f"attempt {attempt}/{max_attempts} failed on '{active_model}': {last_error}. "
                                f"Retrying in {delay:.1f}s..."
                            ),
                        )
                    if _sleep_with_cancel(delay, is_cancelled, sleep_fn):
                        break

            # If the primary model is overloaded (503/429), try fallback Flash models automatically.
            if (
                translations is None
                and last_error is not None
                and last_error.status_code in (429, 503)
                and not (is_cancelled is not None and is_cancelled())
            ):
                for fb_model in [m for m in fallback_candidates if m != active_model]:
                    if is_cancelled is not None and is_cancelled():
                        break
                    if on_log is not None:
                        on_log(
                            "WARN",
                            (
                                f"Batch {batch_num}/{total_batches} ({batch_range}): "
                                f"'{active_model}' unavailable ({last_error.status_code}); "
                                f"trying fallback model '{fb_model}'..."
                            ),
                        )
                    try:
                        translations, _ = _call_gemini_batch(
                            client=client,
                            api_key=clean_key,
                            model=fb_model,
                            system_prompt=system_prompt,
                            batch=batch,
                            source_language=source_language,
                        )
                        active_model = fb_model
                        if on_log is not None:
                            on_log(
                                "INFO",
                                f"Switched active Gemini translation model to '{active_model}'.",
                            )
                        break
                    except Exception as fb_exc:
                        fb_err = (
                            fb_exc
                            if isinstance(fb_exc, TranslationError)
                            else TranslationError(str(fb_exc), retryable=True)
                        )
                        if on_log is not None:
                            on_log(
                                "WARN",
                                f"Fallback model '{fb_model}' failed: {fb_err}",
                            )
                        if fb_err.status_code in (400, 401, 403):
                            last_error = fb_err
                            break

            if is_cancelled is not None and is_cancelled():
                break

            if translations is not None:
                batch_result = [
                    replace(
                        seg,
                        khmer_text=translations.get(seg.index, ""),
                        status=SegmentStatus.TRANSLATED,
                    )
                    for seg in batch
                ]
                updated_segments.extend(batch_result)
                translated_count += len(batch_result)
                if on_batch_updated is not None:
                    on_batch_updated(batch_result)
                if on_log is not None:
                    on_log(
                        "INFO",
                        f"Translated batch {batch_num}/{total_batches} ({batch_range}).",
                    )
            else:
                err_msg = str(last_error or "Unknown translation error.")
                full_err = f"Batch {batch_num}/{total_batches} ({batch_range}) failed: {err_msg}"
                errors.append(full_err)
                if on_log is not None:
                    on_log("ERROR", full_err)

                failed_batch = [
                    replace(seg, status=SegmentStatus.ERROR)
                    for seg in batch
                ]
                updated_segments.extend(failed_batch)
                failed_count += len(failed_batch)
                if on_batch_updated is not None:
                    on_batch_updated(failed_batch)

                # Abort remaining batches immediately on non-retryable fatal errors (e.g. invalid API key).
                if last_error is not None and not last_error.retryable:
                    for remaining_batch in batches[batch_num:]:
                        rem_failed = [
                            replace(seg, status=SegmentStatus.ERROR)
                            for seg in remaining_batch
                        ]
                        updated_segments.extend(rem_failed)
                        failed_count += len(rem_failed)
                        if on_batch_updated is not None:
                            on_batch_updated(rem_failed)
                    break

            if on_progress is not None:
                pct = int((batch_num / total_batches) * 100)
                on_progress(
                    pct,
                    f"Translated {batch_num}/{total_batches} batch(es)",
                )
    finally:
        if owns_client:
            client.close()

    return TranslationResult(
        segments=updated_segments,
        translated_count=translated_count,
        failed_count=failed_count,
        errors=errors,
    )
