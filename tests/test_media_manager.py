"""Tests for authorized media validation, download management, deduplication, history & storage."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from database.repository import ProjectRepository
from services.media_downloader import (
    MediaDownloadError,
    clean_temporary_storage,
    download_authorized_media,
    rename_library_media_file,
    sanitize_media_filename,
    summarize_media_storage,
    validate_media_source,
)


def test_source_validation_and_filename_sanitization() -> None:
    src = validate_media_source(
        "https://cdn.example.com/videos/Drama%20Ep1.mp4",
        custom_filename="Episode:01*? <cut>",
        dns_resolver=lambda _h: ["93.184.216.34"],
    )
    assert src.source_kind == "direct_http"
    assert src.suggested_filename == "Episode_01__ _cut_.mp4"

    page_src = validate_media_source(
        "https://video.example.com/watch/123",
        dns_resolver=lambda _h: ["93.184.216.34"],
    )
    assert page_src.source_kind == "yt_dlp"

    with pytest.raises(MediaDownloadError) as exc_info:
        validate_media_source("http://127.0.0.1/private.mp4")
    assert exc_info.value.restricted is True

    with pytest.raises(MediaDownloadError) as bin_exc:
        validate_media_source(
            "https://cdn.example.com/payload.exe",
            dns_resolver=lambda _h: ["93.184.216.34"],
        )
    assert bin_exc.value.restricted is True

    assert sanitize_media_filename("bad/name:clip", default_ext=".mp4") == "name_clip.mp4"


def test_download_filename_size_limits_and_redirect_ssrf(tmp_path: Path) -> None:
    dl_dir = tmp_path / "downloads"

    # Reject oversized Content-Length before saving
    large_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "video/mp4", "Content-Length": "4096"},
                content=b"x" * 4096,
            )
        )
    )
    with pytest.raises(MediaDownloadError, match="exceeds configured limit"):
        download_authorized_media(
            "https://cdn.example.com/big.mp4",
            output_dir=dl_dir,
            authorized=True,
            max_file_size_bytes=1024,
            http_client=large_client,
        )
    assert not any(dl_dir.rglob("*.part"))

    # Reject streaming overflow even when Content-Length header is absent
    def _gen_chunks():
        yield b"A" * 300
        yield b"B" * 300

    chunked_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "video/mp4"},
                stream=httpx.ByteStream(b"".join(_gen_chunks())),
            )
        )
    )
    with pytest.raises(MediaDownloadError, match="exceeded max limit"):
        download_authorized_media(
            "https://cdn.example.com/stream.mp4",
            output_dir=dl_dir,
            authorized=True,
            max_file_size_bytes=512,
            http_client=chunked_client,
        )
    assert not any(dl_dir.rglob("*.part"))

    # Reject redirect to private/localhost IP (SSRF)
    ssrf_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (
                httpx.Response(302, headers={"Location": "http://127.0.0.1/secret.mp4"})
                if req.url.host == "cdn.example.com"
                else httpx.Response(200, content=b"bad")
            )
        )
    )
    with pytest.raises(MediaDownloadError, match="loopback|private|Blocked"):
        download_authorized_media(
            "https://cdn.example.com/redir.mp4",
            output_dir=dl_dir,
            authorized=True,
            http_client=ssrf_client,
        )


def test_download_cancellation_duplicate_detection_history_and_rename(tmp_path: Path) -> None:
    repo = ProjectRepository(db_path=tmp_path / "media.db", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Media Test", source_type="video", source_path="")
    dl_dir = tmp_path / "downloads"

    # 1. Cooperative cancellation cleans up partial file & logs 'cancelled' in history
    cancel_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "video/mp4", "Content-Length": "100"},
                content=b"Z" * 100,
            )
        )
    )
    with pytest.raises(MediaDownloadError, match="cancelled"):
        download_authorized_media(
            "https://cdn.example.com/cancel_me.mp4",
            output_dir=dl_dir,
            authorized=True,
            repo=repo,
            project_id=proj.id,
            is_cancelled=lambda: True,
            http_client=cancel_client,
        )
    assert not (dl_dir / "cancel_me.mp4").exists()
    assert not any(dl_dir.rglob("*.part"))
    hist = repo.list_download_history()
    assert hist[0]["status"] == "cancelled"

    # 2. Successful download with custom filename + SHA-256 hash stored in history
    payload = b"authorized-drama-mp4-stream-bytes-123456"
    ok_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "video/mp4", "Content-Length": str(len(payload))},
                content=payload,
            )
        )
    )
    res1 = download_authorized_media(
        "https://cdn.example.com/original.mp4",
        output_dir=dl_dir,
        authorized=True,
        custom_filename="Episode_01_Custom",
        repo=repo,
        project_id=proj.id,
        http_client=ok_client,
    )
    assert res1.filename == "Episode_01_Custom.mp4"
    assert res1.is_duplicate is False
    assert len(res1.sha256_hash) == 64
    assert Path(res1.file_path).is_file()

    # 3. Same URL skips network fetch completely & records 'duplicate_skipped'
    def fail_if_called(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("Duplicate URL should not hit network")

    res_dup_url = download_authorized_media(
        "https://cdn.example.com/original.mp4#t=5",
        output_dir=dl_dir,
        authorized=True,
        repo=repo,
        project_id=proj.id,
        http_client=httpx.Client(transport=httpx.MockTransport(fail_if_called)),
    )
    assert res_dup_url.is_duplicate is True
    assert res_dup_url.file_path == res1.file_path

    # 4. Different URL with identical content bytes detects SHA-256 duplicate & keeps library clean
    mirror_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "video/mp4", "Content-Length": str(len(payload))},
                content=payload,
            )
        )
    )
    res_dup_hash = download_authorized_media(
        "https://mirror.example.org/ep1_copy.mp4",
        output_dir=dl_dir,
        authorized=True,
        repo=repo,
        project_id=proj.id,
        http_client=mirror_client,
    )
    assert res_dup_hash.is_duplicate is True
    assert res_dup_hash.file_path == res1.file_path
    assert not (dl_dir / "ep1_copy.mp4").exists()

    # 5. Rename updates both filesystem and SQLite download_history
    renamed = rename_library_media_file(res1.file_path, "Episode_01_Final.mp4", repo=repo)
    assert renamed.name == "Episode_01_Final.mp4"
    assert renamed.is_file()
    latest_hist = repo.list_download_history()
    assert any(r["local_path"] == str(renamed) for r in latest_hist)

    # 6. HTML / 403 source returns restricted=True and logs 'blocked'
    restricted_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(403, headers={"Content-Type": "text/html"}, text="Forbidden")
        )
    )
    with pytest.raises(MediaDownloadError) as blocked_exc:
        download_authorized_media(
            "https://paywall.example.com/vip.mp4",
            output_dir=dl_dir,
            authorized=True,
            repo=repo,
            project_id=proj.id,
            http_client=restricted_client,
        )
    assert blocked_exc.value.restricted is True
    assert repo.list_download_history()[0]["status"] == "blocked"


def test_storage_summary_and_temp_cleanup(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    (storage / "downloads").mkdir(parents=True)
    (storage / "exports").mkdir(parents=True)
    (storage / "temporary").mkdir(parents=True)
    (storage / "cache").mkdir(parents=True)

    (storage / "downloads" / "src.mp4").write_bytes(b"1" * 1000)
    (storage / "exports" / "final.mp4").write_bytes(b"2" * 2000)
    (storage / "temporary" / "chunk_1.wav").write_bytes(b"3" * 500)
    (storage / "cache" / "thumb.png").write_bytes(b"4" * 250)
    (storage / "downloads" / ".partial.mp4.part").write_bytes(b"5" * 125)

    summary = summarize_media_storage(storage)
    assert summary.media_file_count == 2
    assert summary.downloads_bytes == 1125
    assert summary.exports_bytes == 2000
    assert summary.cache_temp_bytes == 875
    assert summary.total_bytes == 3875
    assert summary.free_disk_bytes > 0

    removed, freed = clean_temporary_storage(storage)
    assert removed == 3
    assert freed == 875
    assert (storage / "downloads" / "src.mp4").is_file()
    assert (storage / "exports" / "final.mp4").is_file()
    assert not (storage / "downloads" / ".partial.mp4.part").exists()
