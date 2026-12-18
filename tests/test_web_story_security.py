"""Tests for SSRF-hardened web story extraction, cleanup, and visual story MP4 combine."""

from __future__ import annotations

import shutil
import struct
import subprocess
import wave
from pathlib import Path

import httpx
import pytest

from core.models import Segment, SegmentStatus
from services.story_extractor import extract_story_from_url
from services.story_video import combine_story_with_visual
from services.url_security import (
    UnsafeURLError,
    fetch_public_text_page,
    validate_public_http_url,
)


def _write_tone_wav(path: Path, duration_sec: float = 1.2, sample_rate: int = 44100) -> None:
    total_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 800) * total_frames)


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///C:/Windows/win.ini",
        "ftp://example.com/story.txt",
        "javascript:alert(1)",
        "https://user:pass@example.com/chapter1",
        "http://localhost/secret",
        "http://127.0.0.1:8080/admin",
        "http://[::1]/admin",
        "http://10.0.0.5/internal",
        "http://172.16.4.2/internal",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "https://printer.local/story",
        "https://api.internal/story",
    ],
)
def test_validate_public_http_url_blocks_ssrf_and_non_http(bad_url: str) -> None:
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(bad_url)


def test_validate_public_http_url_blocks_dns_resolving_to_private_ip() -> None:
    with pytest.raises(UnsafeURLError, match="private/loopback|non-public"):
        validate_public_http_url(
            "https://rebind.example.com/chapter",
            dns_resolver=lambda _host: ["127.0.0.1"],
        )

    assert (
        validate_public_http_url(
            "https://public.example.com/chapter",
            dns_resolver=lambda _host: ["93.184.216.34"],
        )
        == "https://public.example.com/chapter"
    )


def test_fetch_public_text_page_blocks_ssrf_redirect_binary_and_oversized() -> None:
    def redirect_to_localhost(request: httpx.Request) -> httpx.Response:
        if request.url.host == "public.example.com":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/admin"})
        return httpx.Response(200, text="should never reach")

    client = httpx.Client(transport=httpx.MockTransport(redirect_to_localhost))
    with pytest.raises(UnsafeURLError, match="loopback|private|Blocked"):
        fetch_public_text_page("https://public.example.com/start", http_client=client)

    pdf_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, headers={"Content-Type": "application/pdf"}, content=b"%PDF-1.7"
            )
        )
    )
    with pytest.raises(RuntimeError, match="Unsupported content type"):
        fetch_public_text_page("https://public.example.com/book", http_client=pdf_client)

    huge_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, headers={"Content-Type": "text/html; charset=utf-8"}, text="A" * 5000
            )
        )
    )
    with pytest.raises(RuntimeError, match="maximum permitted size"):
        fetch_public_text_page("https://public.example.com/huge", max_bytes=1024, http_client=huge_client)


def test_extract_story_strips_ads_nav_and_blocks_paywall_or_captcha() -> None:
    html = """
    <html>
      <head><title>第一章 侠客行</title></head>
      <body>
        <header><nav><a href="/">首页</a><a href="/login">登录</a></nav></header>
        <aside class="advertisement">赞助商广告内容</aside>
        <div id="ad-banner">点击下载App领红包</div>
        <article>
          <h1>第一章 侠客行</h1>
          <p>夜色深沉，古道上寒风呼啸，一位黑衣少年缓步走进客栈。</p>
          <p>掌柜抬头看了一眼，低声说道：“客官，外面风雪大，快请进屋暖和一下。”</p>
        </article>
        <div class="comment-section">读者评论：太好看了！</div>
        <footer>版权所有 2026</footer>
      </body>
    </html>
    """
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/html; charset=utf-8"}, text=html)
        )
    )
    story = extract_story_from_url("https://story.example.com/ch1", http_client=client)
    assert "夜色深沉" in story.raw_text
    assert "掌柜抬头" in story.raw_text
    assert "赞助商广告" not in story.raw_text
    assert "点击下载App" not in story.raw_text
    assert "读者评论" not in story.raw_text
    assert len(story.segments) >= 2

    captcha_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body>Please verify you are human (cf-chl-bypass)</body></html>",
            )
        )
    )
    with pytest.raises(RuntimeError, match="CAPTCHA|access|automated"):
        extract_story_from_url("https://story.example.com/gated", http_client=captcha_client)


def test_combine_story_with_image_produces_validated_mp4(tmp_path: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    cover_png = tmp_path / "cover.png"
    subprocess.run(
        [ffmpeg_path, "-y", "-f", "lavfi", "-i", "color=c=navy:s=320x240:d=1", "-frames:v", "1", str(cover_png)],
        check=True,
        capture_output=True,
    )

    clip_wav = tmp_path / "khmer_line1.wav"
    _write_tone_wav(clip_wav, duration_sec=1.1)

    segments = [
        Segment(
            index=1,
            start_seconds=0.0,
            end_seconds=1.1,
            original_text="夜色深沉，少年走进客栈。",
            khmer_text="រាត្រីស្ងាត់ជ្រងំ យុវជនបានដើរចូលទៅក្នុងផ្ទះសំណាក់។",
            status=SegmentStatus.OK,
            audio_path=str(clip_wav),
        )
    ]
    out_mp4 = tmp_path / "story_combined.mp4"
    res = combine_story_with_visual(
        str(cover_png),
        segments,
        str(out_mp4),
        subtitle_mode="burn_in",
        resolution=(320, 240),
        fps=24.0,
    )
    assert Path(res.output_path).is_file()
    assert res.validation.valid is True
    assert bool(res.validation.audio_codec)
    assert bool(res.validation.video_codec)
    assert res.validation.audio_duration_seconds >= 0.8
    assert res.duration_seconds >= 0.8
