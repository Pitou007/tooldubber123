"""Authorized media source validation, downloading, deduplication, and storage management."""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urljoin, urlparse, urlunparse

import httpx

from services.url_security import UnsafeURLError, validate_public_http_url

if TYPE_CHECKING:
    from database.repository import ProjectRepository

SUPPORTED_MEDIA_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".mp3",
    ".wav",
    ".m4a",
}
_BLOCKED_BINARY_EXTENSIONS = {
    ".exe",
    ".msi",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".js",
    ".dll",
    ".scr",
    ".com",
    ".iso",
}
_ALLOWED_DIRECT_MIME_PREFIXES = ("video/", "audio/", "application/octet-stream")
_RESTRICTED_KEYWORDS = (
    "drm",
    "widevine",
    "fairplay",
    "playready",
    "private video",
    "sign in",
    "login",
    "members-only",
    "payment",
    "paywall",
    "http error 401",
    "http error 403",
    "requires authentication",
    "confirm your age",
    "not available in your country",
)

DEFAULT_MAX_MEDIA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_MAX_REDIRECT_HOPS = 5
_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class MediaDownloadError(RuntimeError):
    """Raised when media download fails, exceeds size limits, or is blocked by policy/DRM."""

    def __init__(self, message: str, *, restricted: bool = False) -> None:
        super().__init__(message)
        self.restricted = restricted


@dataclass(slots=True)
class MediaSourceValidation:
    """Validated media URL classification before starting transfer."""

    clean_url: str
    normalized_url: str
    source_kind: str  # "direct_http" | "yt_dlp"
    suggested_filename: str
    extension: str


@dataclass(slots=True)
class DownloadResult:
    """Result returned after downloading or deduplicating an authorized media file."""

    url: str
    file_path: str
    title: str
    file_size_bytes: int
    filename: str = ""
    sha256_hash: str = ""
    source_kind: str = "direct_http"
    mime_type: str = ""
    is_duplicate: bool = False
    duplicate_of_path: str = ""


@dataclass(slots=True)
class StorageSummary:
    """Disk consumption breakdown across Hakz Tool workspace directories."""

    total_bytes: int
    downloads_bytes: int
    exports_bytes: int
    cache_temp_bytes: int
    free_disk_bytes: int
    media_file_count: int


def normalize_media_url(url: str) -> str:
    """Canonicalize an HTTP/HTTPS URL for duplicate matching (drops URL fragment)."""
    clean = validate_public_http_url(url)
    parsed = urlparse(clean)
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path,
            parsed.params,
            parsed.query,
            "",
        )
    )


def sanitize_media_filename(name: str, default_ext: str = ".mp4") -> str:
    """Sanitize a user- or server-supplied filename for safe Windows/POSIX storage."""
    raw = Path(unquote((name or "").strip())).name
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", raw).strip(" .")
    if not cleaned:
        cleaned = "downloaded_media"
    ext = Path(cleaned).suffix.lower()
    if not ext:
        cleaned = f"{cleaned}{default_ext if default_ext.startswith('.') else '.' + default_ext}"
    elif ext in _BLOCKED_BINARY_EXTENSIONS:
        raise MediaDownloadError(
            f"Filename extension '{ext}' is blocked for safety. Use a supported audio/video extension."
        )
    return cleaned[:180]


def resolve_unique_media_path(dest_dir: Path, filename: str) -> Path:
    """Return a collision-free path inside ``dest_dir`` using ``stem (N).ext``."""
    safe_name = sanitize_media_filename(filename)
    candidate = dest_dir / safe_name
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    for idx in range(1, 1000):
        numbered = dest_dir / f"{stem} ({idx}){suffix}"
        if not numbered.exists():
            return numbered
    return dest_dir / f"{stem}_{int(time.time())}{suffix}"


def compute_file_sha256(file_path: str | Path) -> str:
    """Stream-hash a media file with SHA-256 without loading it into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def find_existing_file_by_hash(search_dir: Path, sha256_hash: str) -> Path | None:
    """Scan existing media files in ``search_dir`` for a matching SHA-256 digest."""
    if not sha256_hash or not search_dir.is_dir():
        return None
    for candidate in search_dir.rglob("*"):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS:
            if compute_file_sha256(candidate) == sha256_hash:
                return candidate
    return None


def validate_media_source(
    url: str,
    *,
    custom_filename: str | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> MediaSourceValidation:
    """Validate URL safety (HTTP/HTTPS, non-SSRF) and classify supported media source."""
    try:
        clean_url = validate_public_http_url(url, dns_resolver=dns_resolver)
    except UnsafeURLError as exc:
        raise MediaDownloadError(str(exc), restricted=True) from exc

    parsed = urlparse(clean_url)
    url_name = Path(unquote(parsed.path)).name
    ext = Path(url_name).suffix.lower()
    if ext in _BLOCKED_BINARY_EXTENSIONS:
        raise MediaDownloadError(
            f"Unsupported or unsafe file type '{ext}'. Provide a direct media link or permitted video page.",
            restricted=True,
        )

    source_kind = "direct_http" if ext in SUPPORTED_MEDIA_EXTENSIONS else "yt_dlp"
    default_ext = ext if ext in SUPPORTED_MEDIA_EXTENSIONS else ".mp4"
    raw_name = custom_filename.strip() if custom_filename and custom_filename.strip() else (url_name or "downloaded_media")
    suggested = sanitize_media_filename(raw_name, default_ext=default_ext)
    return MediaSourceValidation(
        clean_url=clean_url,
        normalized_url=normalize_media_url(clean_url),
        source_kind=source_kind,
        suggested_filename=suggested,
        extension=Path(suggested).suffix.lower(),
    )


def _validate_media_url(url: str) -> str:
    return validate_public_http_url(url)


def _cleanup_partial_file(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _download_direct_media(
    url: str,
    dest_dir: Path,
    *,
    target_filename: str,
    max_file_size_bytes: int,
    on_progress: Callable[[int, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    http_client: httpx.Client | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> tuple[Path, str]:
    dest_path = resolve_unique_media_path(dest_dir, target_filename)
    part_path = dest_path.with_name(f".{dest_path.name}.part")

    owns_client = http_client is None
    timeout = httpx.Timeout(connect=12.0, read=60.0, write=15.0, pool=10.0)
    client = http_client or httpx.Client(timeout=timeout, follow_redirects=False)
    current_url = url
    mime_type = ""
    start_ts = time.monotonic()

    try:
        for hop in range(_MAX_REDIRECT_HOPS + 1):
            try:
                validate_public_http_url(current_url, dns_resolver=dns_resolver)
            except UnsafeURLError as exc:
                raise MediaDownloadError(str(exc), restricted=True) from exc
            with client.stream("GET", current_url, follow_redirects=False) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = (resp.headers.get("Location") or "").strip()
                    if not location:
                        raise MediaDownloadError(
                            f"Redirect (HTTP {resp.status_code}) missing Location header."
                        )
                    if hop >= _MAX_REDIRECT_HOPS:
                        raise MediaDownloadError("Exceeded maximum HTTP redirects while fetching media.")
                    try:
                        current_url = validate_public_http_url(
                            urljoin(current_url, location), dns_resolver=dns_resolver
                        )
                    except UnsafeURLError as exc:
                        raise MediaDownloadError(str(exc), restricted=True) from exc
                    continue

                if resp.status_code in (401, 402, 403, 407, 451):
                    raise MediaDownloadError(
                        f"Download denied by server (HTTP {resp.status_code}). "
                        "This source restricts access or requires login/payment. "
                        "Hakz Tool never bypasses access controls—if you already own this file locally, use 'Import Local Video'.",
                        restricted=True,
                    )
                if resp.status_code >= 400:
                    raise MediaDownloadError(f"Download failed with HTTP {resp.status_code}.")

                raw_ct = (resp.headers.get("Content-Type") or "").lower().strip()
                mime_type = raw_ct.split(";", 1)[0].strip()
                if mime_type and (
                    mime_type.startswith("text/html")
                    or mime_type == "application/xhtml+xml"
                ):
                    raise MediaDownloadError(
                        f"URL returned HTML webpage ('{mime_type}') instead of a playable media stream. "
                        "Use a direct media URL or import a permitted local video file.",
                        restricted=True,
                    )
                if mime_type and not mime_type.startswith(_ALLOWED_DIRECT_MIME_PREFIXES):
                    raise MediaDownloadError(
                        f"Unsupported media content type '{mime_type}'.",
                        restricted=True,
                    )

                raw_cl = (resp.headers.get("Content-Length") or "").strip()
                total = int(raw_cl) if raw_cl.isdigit() else 0
                if total > max_file_size_bytes:
                    max_mb = max_file_size_bytes / (1024 * 1024)
                    actual_mb = total / (1024 * 1024)
                    raise MediaDownloadError(
                        f"Remote file size ({actual_mb:.1f} MB) exceeds configured limit ({max_mb:.1f} MB)."
                    )

                if total > 0:
                    free_bytes = shutil.disk_usage(dest_dir).free
                    if total >= free_bytes:
                        raise MediaDownloadError(
                            "Not enough free disk space in workspace storage for this download."
                        )

                downloaded = 0
                with open(part_path, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if is_cancelled is not None and is_cancelled():
                            raise MediaDownloadError("Download cancelled by user.")
                        downloaded += len(chunk)
                        if downloaded > max_file_size_bytes:
                            max_mb = max_file_size_bytes / (1024 * 1024)
                            raise MediaDownloadError(
                                f"Download aborted: transferred bytes exceeded max limit ({max_mb:.1f} MB)."
                            )
                        fh.write(chunk)
                        if on_progress is not None:
                            elapsed = max(0.05, time.monotonic() - start_ts)
                            speed_mb_s = (downloaded / (1024 * 1024)) / elapsed
                            if total > 0:
                                pct = min(99, int((downloaded / total) * 100))
                                on_progress(
                                    pct,
                                    (
                                        f"Downloading {dest_path.name}: {pct}% "
                                        f"({downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB, {speed_mb_s:.1f} MB/s)"
                                    ),
                                )
                            else:
                                on_progress(
                                    50,
                                    f"Downloading {dest_path.name}: {downloaded / (1024 * 1024):.1f} MB ({speed_mb_s:.1f} MB/s)",
                                )
                break
        else:
            raise MediaDownloadError("Download aborted after too many redirects.")
    except Exception:
        _cleanup_partial_file(part_path)
        raise
    finally:
        if owns_client:
            client.close()

    if not part_path.is_file() or part_path.stat().st_size == 0:
        _cleanup_partial_file(part_path)
        raise MediaDownloadError("Downloaded media file is empty.")

    part_path.replace(dest_path)
    return dest_path, mime_type


def download_authorized_media(
    url: str,
    output_dir: str | Path,
    authorized: bool,
    *,
    custom_filename: str | None = None,
    max_file_size_bytes: int | None = None,
    check_duplicates: bool = True,
    repo: ProjectRepository | None = None,
    project_id: int | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    http_client: httpx.Client | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> DownloadResult:
    """Validate, deduplicate, and download user-authorized, non-DRM media safely."""
    if not authorized:
        raise PermissionError(
            "Download requires confirming that you own or are legally authorized to download this media."
        )

    size_limit = int(max_file_size_bytes if max_file_size_bytes and max_file_size_bytes > 0 else DEFAULT_MAX_MEDIA_BYTES)
    validation = validate_media_source(
        url, custom_filename=custom_filename, dns_resolver=dns_resolver
    )
    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. URL-level duplicate check before hitting the network
    if check_duplicates and repo is not None:
        dup = repo.find_duplicate_download(normalized_url=validation.normalized_url)
        if dup is not None:
            existing = Path(dup["local_path"])
            if on_log is not None:
                on_log(
                    "INFO",
                    f"Duplicate URL skipped: '{existing.name}' is already in Media Library.",
                )
            if on_progress is not None:
                on_progress(100, f"Already downloaded ({existing.name})")
            repo.record_download_history(
                project_id=project_id,
                url=validation.clean_url,
                normalized_url=validation.normalized_url,
                title=dup.get("title") or existing.stem,
                filename=existing.name,
                local_path=str(existing),
                source_kind=dup.get("source_kind") or validation.source_kind,
                mime_type=dup.get("mime_type") or "",
                file_size_bytes=existing.stat().st_size,
                sha256_hash=dup.get("sha256_hash") or compute_file_sha256(existing),
                status="duplicate_skipped",
            )
            return DownloadResult(
                url=validation.clean_url,
                file_path=str(existing),
                title=dup.get("title") or existing.stem,
                filename=existing.name,
                file_size_bytes=existing.stat().st_size,
                sha256_hash=dup.get("sha256_hash") or "",
                source_kind=validation.source_kind,
                mime_type=dup.get("mime_type") or "",
                is_duplicate=True,
                duplicate_of_path=str(existing),
            )

    source_kind = validation.source_kind
    use_direct = source_kind == "direct_http" or http_client is not None
    mime_type = ""
    title = Path(validation.suggested_filename).stem

    try:
        if use_direct:
            source_kind = "direct_http"
            if on_log is not None:
                on_log("INFO", f"Downloading authorized direct media: {validation.clean_url}")
            final_file, mime_type = _download_direct_media(
                validation.clean_url,
                dest_dir,
                target_filename=validation.suggested_filename,
                max_file_size_bytes=size_limit,
                on_progress=on_progress,
                is_cancelled=is_cancelled,
                http_client=http_client,
                dns_resolver=dns_resolver,
            )
            title = final_file.stem
        else:
            import yt_dlp

            if on_log is not None:
                on_log("INFO", f"Resolving authorized media via yt-dlp: {validation.clean_url}")

            downloaded_path = ""

            def _hook(d: dict) -> None:
                nonlocal downloaded_path
                if is_cancelled is not None and is_cancelled():
                    raise MediaDownloadError("Download cancelled by user.")
                status = d.get("status")
                if status == "downloading":
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    done = d.get("downloaded_bytes") or 0
                    if total > size_limit or done > size_limit:
                        max_mb = size_limit / (1024 * 1024)
                        raise MediaDownloadError(
                            f"Download aborted: media size exceeds limit ({max_mb:.1f} MB)."
                        )
                    if total > 0 and on_progress is not None:
                        pct = min(99, int((done / total) * 100))
                        on_progress(
                            pct,
                            f"Downloading media ({pct}% - {done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)...",
                        )
                elif status == "finished":
                    downloaded_path = str(d.get("filename") or "")

            custom_stem = (
                Path(sanitize_media_filename(custom_filename)).stem
                if custom_filename and custom_filename.strip()
                else ""
            )
            out_tmpl = (
                str(dest_dir / f"{custom_stem}.%(ext)s")
                if custom_stem
                else str(dest_dir / "%(title).80s [%(id)s].%(ext)s")
            )
            ydl_opts = {
                "outtmpl": out_tmpl,
                "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "merge_output_format": "mp4",
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "allow_unplayable_formats": False,
                "progress_hooks": [_hook],
            }

            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(validation.clean_url, download=False)
                    if not info:
                        raise MediaDownloadError("Source did not return playable media metadata.")
                    est_size = int(info.get("filesize") or info.get("filesize_approx") or 0)
                    if est_size > size_limit:
                        raise MediaDownloadError(
                            f"Estimated media size ({est_size / (1024 * 1024):.1f} MB) exceeds limit ({size_limit / (1024 * 1024):.1f} MB)."
                        )
                    title = str(info.get("title") or custom_stem or "downloaded_video")
                    info = ydl.extract_info(validation.clean_url, download=True)
                    if not downloaded_path or not Path(downloaded_path).is_file():
                        downloaded_path = str(ydl.prepare_filename(info))
                        mp4_candidate = Path(downloaded_path).with_suffix(".mp4")
                        if mp4_candidate.is_file():
                            downloaded_path = str(mp4_candidate)
            except MediaDownloadError:
                raise
            except Exception as exc:
                msg = str(exc)
                lowered = msg.lower()
                if any(k in lowered for k in _RESTRICTED_KEYWORDS):
                    raise MediaDownloadError(
                        "Media is DRM-protected, private, paywalled, or requires authentication. "
                        "Hakz Tool never bypasses DRM or security controls. "
                        "If you own a local copy, use 'Import Local Video'.",
                        restricted=True,
                    ) from exc
                raise MediaDownloadError(f"Media download failed: {msg}") from exc

            final_file = Path(downloaded_path)
            if not final_file.is_file() or final_file.stat().st_size == 0:
                raise MediaDownloadError("Downloaded media file could not be found on disk.")
            if final_file.stat().st_size > size_limit:
                _cleanup_partial_file(final_file)
                raise MediaDownloadError(
                    f"Downloaded file exceeded max permitted size ({size_limit / (1024 * 1024):.1f} MB)."
                )

    except MediaDownloadError as exc:
        if repo is not None:
            status = "cancelled" if "cancelled" in str(exc).lower() else ("blocked" if exc.restricted else "failed")
            repo.record_download_history(
                project_id=project_id,
                url=validation.clean_url,
                normalized_url=validation.normalized_url,
                title=title,
                filename=validation.suggested_filename,
                source_kind=source_kind,
                status=status,
                error_message=str(exc),
            )
        raise
    except Exception as exc:
        if repo is not None:
            repo.record_download_history(
                project_id=project_id,
                url=validation.clean_url,
                normalized_url=validation.normalized_url,
                title=title,
                filename=validation.suggested_filename,
                source_kind=source_kind,
                status="failed",
                error_message=str(exc),
            )
        raise

    # 2. Content SHA-256 duplicate detection across DB & local library
    sha256_hash = compute_file_sha256(final_file)
    size_bytes = final_file.stat().st_size
    if check_duplicates:
        dup_path: Path | None = None
        if repo is not None:
            dup_rec = repo.find_duplicate_download(sha256_hash=sha256_hash)
            if dup_rec and Path(dup_rec["local_path"]).resolve() != final_file.resolve():
                dup_path = Path(dup_rec["local_path"])
        if dup_path is None:
            for existing in dest_dir.rglob("*"):
                if (
                    existing.is_file()
                    and existing.resolve() != final_file.resolve()
                    and existing.stat().st_size == size_bytes
                    and compute_file_sha256(existing) == sha256_hash
                ):
                    dup_path = existing
                    break
        if dup_path is not None and dup_path.is_file():
            _cleanup_partial_file(final_file)
            if on_log is not None:
                on_log(
                    "INFO",
                    f"Duplicate file content detected (SHA-256 match); reusing '{dup_path.name}'.",
                )
            if on_progress is not None:
                on_progress(100, f"Duplicate content reused ({dup_path.name})")
            if repo is not None:
                repo.record_download_history(
                    project_id=project_id,
                    url=validation.clean_url,
                    normalized_url=validation.normalized_url,
                    title=title,
                    filename=dup_path.name,
                    local_path=str(dup_path),
                    source_kind=source_kind,
                    mime_type=mime_type,
                    file_size_bytes=dup_path.stat().st_size,
                    sha256_hash=sha256_hash,
                    status="duplicate_skipped",
                )
            return DownloadResult(
                url=validation.clean_url,
                file_path=str(dup_path),
                title=title,
                filename=dup_path.name,
                file_size_bytes=dup_path.stat().st_size,
                sha256_hash=sha256_hash,
                source_kind=source_kind,
                mime_type=mime_type,
                is_duplicate=True,
                duplicate_of_path=str(dup_path),
            )

    if on_progress is not None:
        on_progress(100, f"Media download complete ({final_file.name})")

    if repo is not None:
        repo.record_download_history(
            project_id=project_id,
            url=validation.clean_url,
            normalized_url=validation.normalized_url,
            title=title,
            filename=final_file.name,
            local_path=str(final_file),
            source_kind=source_kind,
            mime_type=mime_type,
            file_size_bytes=size_bytes,
            sha256_hash=sha256_hash,
            status="completed",
        )

    return DownloadResult(
        url=validation.clean_url,
        file_path=str(final_file),
        title=title,
        filename=final_file.name,
        file_size_bytes=size_bytes,
        sha256_hash=sha256_hash,
        source_kind=source_kind,
        mime_type=mime_type,
        is_duplicate=False,
    )


def summarize_media_storage(storage_dir: Path) -> StorageSummary:
    """Compute byte usage breakdown across workspace storage subfolders and free disk space."""
    total = 0
    downloads = 0
    exports = 0
    cache_temp = 0
    media_count = 0
    if storage_dir.is_dir():
        for p in storage_dir.rglob("*"):
            if not p.is_file():
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            total += sz
            parts = {part.lower() for part in p.relative_to(storage_dir).parts}
            if "downloads" in parts:
                downloads += sz
            if "exports" in parts:
                exports += sz
            if "cache" in parts or "temporary" in parts or p.suffix.lower() == ".part":
                cache_temp += sz
            if (
                p.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS
                and "cache" not in parts
                and "temporary" not in parts
            ):
                media_count += 1
        free_bytes = shutil.disk_usage(storage_dir).free
    else:
        free_bytes = shutil.disk_usage(storage_dir.parent if storage_dir.parent.exists() else Path.cwd()).free
    return StorageSummary(
        total_bytes=total,
        downloads_bytes=downloads,
        exports_bytes=exports,
        cache_temp_bytes=cache_temp,
        free_disk_bytes=free_bytes,
        media_file_count=media_count,
    )


def clean_temporary_storage(storage_dir: Path) -> tuple[int, int]:
    """Delete files inside ``temporary/``, ``cache/``, and orphaned ``.part`` files."""
    removed = 0
    freed = 0
    if not storage_dir.is_dir():
        return 0, 0
    for target_name in ("temporary", "cache"):
        sub = storage_dir / target_name
        if not sub.is_dir():
            continue
        for p in list(sub.rglob("*")):
            if p.is_file():
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    removed += 1
                    freed += sz
                except OSError:
                    pass
    for part in list(storage_dir.rglob("*.part")):
        if part.is_file():
            try:
                sz = part.stat().st_size
                part.unlink()
                removed += 1
                freed += sz
            except OSError:
                pass
    return removed, freed


def rename_library_media_file(
    file_path: str | Path,
    new_name: str,
    *,
    repo: ProjectRepository | None = None,
) -> Path:
    """Safely rename a library media file on disk and update download history."""
    src = Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(f"Media file not found: {file_path}")
    clean_name = sanitize_media_filename(new_name, default_ext=src.suffix or ".mp4")
    dst = src.with_name(clean_name)
    if dst.resolve() == src.resolve():
        return src
    if dst.exists():
        raise FileExistsError(f"A file named '{clean_name}' already exists in '{src.parent}'.")
    src.rename(dst)
    if repo is not None:
        repo.update_download_local_path(
            old_path=str(src), new_path=str(dst), new_filename=dst.name
        )
    return dst


def delete_library_media_file(file_path: str | Path) -> bool:
    """Delete a media file from workspace storage."""
    src = Path(file_path)
    if src.is_file():
        src.unlink()
        return True
    return False
