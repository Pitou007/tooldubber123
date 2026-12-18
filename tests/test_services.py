"""Unit and integration tests for Hakz Tool infrastructure, DB, and services."""

from __future__ import annotations

import shutil
import subprocess
import sys
import wave
import zipfile
from array import array
from pathlib import Path
from types import SimpleNamespace

import docx
import httpx
import pytest

from core.models import Segment, SegmentStatus
from database.repository import ProjectRepository
from infrastructure.credentials import (
    DPAPI_PREFIX,
    get_gemini_api_key,
    protect_secret,
    set_gemini_api_key,
    unprotect_secret,
)
from infrastructure.hardware import (
    detect_hardware_profile,
    format_hardware_summary,
    parse_cpu_generation,
)
from services.document_importer import import_document, split_story_to_segments
from services.long_video_pipeline import (
    deduplicate_overlap_segments,
    iter_wav_chunks,
    transcribe_video_resumable,
)
from services.media_downloader import MediaDownloadError, download_authorized_media
from services.story_extractor import StoryExtractionError, extract_story_from_url
from services.video_editor import VideoEditOptions, build_atempo_chain, render_edited_mp4


def _write_tone_wav(
    path: Path, duration_sec: float, sample_rate: int = 16000, channels: int = 1
) -> None:
    frames = max(1, int(round(duration_sec * sample_rate)))
    pcm = array("h")
    for _ in range(frames):
        for _ in range(channels):
            pcm.append(1000)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def test_hardware_detection_and_cpu_generation_parser() -> None:
    assert parse_cpu_generation("13th Gen Intel(R) Core(TM) i7-13650HX") == "13th Gen (i7)"
    assert parse_cpu_generation("Intel(R) Core(TM) i7-12700H") == "12th Gen"

    profile = detect_hardware_profile()
    assert profile.cpu_threads >= 1
    assert profile.ram_total_gb >= 0.0
    assert profile.recommended_device in ("cuda", "cpu")
    summary = format_hardware_summary(profile)
    assert "CPU:" in summary
    assert "RAM:" in summary


def test_credentials_dpapi_and_env_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "settings.json"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_gemini_api_key(cfg) == ""

    monkeypatch.setenv("GEMINI_API_KEY", "env-key-xyz")
    assert get_gemini_api_key(cfg) == "env-key-xyz"

    set_gemini_api_key("user-secret-key", config_path=cfg)
    raw_file = cfg.read_text(encoding="utf-8")
    if sys.platform == "win32":
        assert "user-secret-key" not in raw_file
        assert DPAPI_PREFIX in raw_file
        token = protect_secret("abc123")
        assert token.startswith(DPAPI_PREFIX)
        assert unprotect_secret(token) == "abc123"

    assert get_gemini_api_key(cfg) == "user-secret-key"


def test_sqlite_repository_projects_checkpoints_and_history(tmp_path: Path) -> None:
    db_file = tmp_path / "hakz.db"
    ws_root = tmp_path / "workspaces"
    repo = ProjectRepository(db_path=db_file, workspaces_root=ws_root)

    proj = repo.create_project(
        name="Drama Ep 1",
        source_type="video",
        source_path="ep1.mp4",
        source_language="Chinese",
    )
    assert Path(proj.workspace_dir).is_dir()

    segs = [
        Segment(index=1, start_seconds=0.0, end_seconds=2.0, original_text="你好"),
        Segment(index=2, start_seconds=2.1, end_seconds=4.0, original_text="再见"),
    ]
    repo.save_segments(proj.id, segs)
    loaded = repo.load_segments(proj.id)
    assert len(loaded) == 2
    assert loaded[0].original_text == "你好"

    # Incremental upsert + checkpoint
    segs[0].khmer_text = "សួស្តី"
    segs[0].status = SegmentStatus.TRANSLATED
    repo.upsert_segments(proj.id, [segs[0]])
    repo.update_checkpoint(
        proj.id,
        status="translated",
        last_completed_stage="translate",
        checkpoint_updates={"completed_batches": 1},
    )
    refreshed = repo.get_project(proj.id)
    assert refreshed is not None
    assert refreshed.status == "translated"
    assert refreshed.checkpoint["completed_batches"] == 1
    assert repo.load_segments(proj.id)[0].khmer_text == "សួស្តី"

    job_id = repo.start_job(proj.id, "translate", "Translating batch 1")
    repo.finish_job(job_id, "completed", 100, "Done")
    history = repo.list_history(project_id=proj.id)
    assert len(history) == 1
    assert history[0].status == "completed"

    repo.delete_project(proj.id)
    assert repo.get_project(proj.id) is None


def test_document_importer_txt_docx_pdf_and_epub(tmp_path: Path) -> None:
    # 1) TXT (GB18030 Chinese)
    txt_file = tmp_path / "story_zh.txt"
    txt_file.write_bytes("第一句话。第二句话！".encode("gb18030"))
    res_txt = import_document(str(txt_file))
    assert res_txt.file_type == "TXT"
    assert len(res_txt.segments) == 2
    assert res_txt.segments[0].original_text == "第一句话。"

    # 2) DOCX
    docx_file = tmp_path / "script.docx"
    doc = docx.Document()
    doc.add_paragraph("Opening scene in Beijing.")
    doc.add_paragraph("Dialogue line two.")
    doc.save(str(docx_file))
    res_docx = import_document(str(docx_file))
    assert res_docx.file_type == "DOCX"
    assert len(res_docx.segments) == 2

    # 3) EPUB
    epub_file = tmp_path / "novel.epub"
    with zipfile.ZipFile(epub_file, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>Khmer Drama Story</dc:title></metadata>"
            "<manifest>"
            '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine><itemref idref="ch1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            "<html><body><h1>Chapter 1</h1><p>英雄来了。大家快看！</p></body></html>",
        )
    res_epub = import_document(str(epub_file))
    assert res_epub.file_type == "EPUB"
    assert res_epub.title == "Khmer Drama Story"
    assert len(res_epub.segments) >= 2

    # 4) PDF (minimal valid PDF 1.4 with readable text)
    pdf_file = tmp_path / "sample.pdf"
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 44 >> stream\n"
        b"BT /F1 12 Tf 20 100 Td (Hello PDF Story.) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000335 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n405\n%%EOF\n"
    )
    pdf_file.write_bytes(pdf_bytes)
    res_pdf = import_document(str(pdf_file))
    assert res_pdf.file_type == "PDF"
    assert "Hello PDF Story." in res_pdf.raw_text

    assert len(split_story_to_segments("Line 1. Line 2.")) == 2


def test_story_extractor_public_and_refuses_restricted_pages() -> None:
    def ok_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                "<html><head><title>Drama Novel</title></head>"
                "<body><article><p>第一章 开始了。</p><p>主角走进了宫殿。</p></article></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        story = extract_story_from_url("https://example.com/story/1", http_client=client)
        assert story.title == "Drama Novel"
        assert len(story.segments) >= 2

    def blocked_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Forbidden")

    with httpx.Client(transport=httpx.MockTransport(blocked_handler)) as client:
        with pytest.raises(StoryExtractionError, match="Access restricted"):
            extract_story_from_url("https://example.com/paywall", http_client=client)


def test_media_downloader_requires_authorization_and_streams_direct_media(
    tmp_path: Path,
) -> None:
    with pytest.raises(PermissionError, match="authorized"):
        download_authorized_media(
            "https://example.com/video.mp4",
            output_dir=tmp_path,
            authorized=False,
        )

    def ok_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"fake-mp4-bytes",
            headers={"Content-Length": "14"},
        )

    progress: list[int] = []
    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        res = download_authorized_media(
            "https://example.com/clip.mp4",
            output_dir=tmp_path,
            authorized=True,
            on_progress=lambda pct, _msg: progress.append(pct),
            http_client=client,
        )
    assert Path(res.file_path).is_file()
    assert res.file_size_bytes == 14
    assert progress[-1] == 100

    def denied_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Forbidden")

    with httpx.Client(transport=httpx.MockTransport(denied_handler)) as client:
        with pytest.raises(MediaDownloadError, match="403"):
            download_authorized_media(
                "https://example.com/private.mp4",
                output_dir=tmp_path,
                authorized=True,
                http_client=client,
            )


def test_chunked_long_video_transcription_and_checkpoint_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = ProjectRepository(db_path=tmp_path / "db.sqlite", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Long Drama", source_type="video", source_path="long.mp4")

    wav_path = Path(proj.workspace_dir) / "extracted_16k_mono.wav"
    _write_tone_wav(wav_path, duration_sec=2.5, sample_rate=16000, channels=1)
    assert sum(1 for _ in iter_wav_chunks(str(wav_path), chunk_seconds=1)) == 3

    monkeypatch.setattr(
        "services.long_video_pipeline.extract_audio_to_wav",
        lambda _src, dst: Path(dst).write_bytes(wav_path.read_bytes()) or dst,
    )

    chunk_calls = 0

    class FakeModel:
        def transcribe(self, _audio, language=None, vad_filter: bool = True):
            nonlocal chunk_calls
            chunk_calls += 1
            if chunk_calls == 2:
                raise RuntimeError("Simulated mid-job crash at chunk 2")
            return (
                iter([SimpleNamespace(start=0.1, end=0.8, text=f"Line {chunk_calls}")]),
                SimpleNamespace(language="zh", language_probability=0.95, duration=1.0),
            )

    monkeypatch.setattr(
        "services.long_video_pipeline._load_whisper_model",
        lambda *_args, **_kwargs: FakeModel(),
    )

    # First run fails on chunk 2 after saving chunk 1 checkpoint
    with pytest.raises(RuntimeError, match="Simulated mid-job crash"):
        transcribe_video_resumable(
            video_path="long.mp4",
            workspace_dir=proj.workspace_dir,
            model_size="small",
            language_label="Chinese",
            chunk_seconds=1,
            repo=repo,
            project_id=proj.id,
            resume=False,
        )

    mid_state = repo.get_project(proj.id)
    assert mid_state is not None
    assert mid_state.checkpoint["completed_chunks"] == 1
    assert len(repo.load_segments(proj.id)) == 1

    # Resume with working model -> skips chunk 1 and finishes chunks 2 and 3
    class WorkingModel:
        def transcribe(self, _audio, language=None, vad_filter: bool = True):
            nonlocal chunk_calls
            chunk_calls += 1
            return (
                iter([SimpleNamespace(start=0.1, end=0.8, text=f"Resumed {chunk_calls}")]),
                SimpleNamespace(language="zh", language_probability=0.95, duration=1.0),
            )

    monkeypatch.setattr(
        "services.long_video_pipeline._load_whisper_model",
        lambda *_args, **_kwargs: WorkingModel(),
    )

    resumed = transcribe_video_resumable(
        video_path="long.mp4",
        workspace_dir=proj.workspace_dir,
        model_size="small",
        language_label="Chinese",
        chunk_seconds=1,
        repo=repo,
        project_id=proj.id,
        resume=True,
    )
    assert len(resumed.segments) == 3
    assert resumed.segments[0].original_text == "Line 1"
    assert resumed.segments[1].start_seconds >= 1.0
    assert resumed.segments[2].start_seconds >= 2.0


def test_video_editor_speed_trim_and_subtitle_export(tmp_path: Path) -> None:
    assert "atempo=2.0000,atempo=1.2500" == build_atempo_chain(2.5)
    assert "atempo=0.5000,atempo=0.8000" == build_atempo_chain(0.4)

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    src_mp4 = tmp_path / "src.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=3",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    clip = tmp_path / "dub1.wav"
    _write_tone_wav(clip, duration_sec=0.8, sample_rate=44100, channels=2)
    segs = [
        Segment(
            index=1,
            start_seconds=0.5,
            end_seconds=2.0,
            original_text="你好",
            khmer_text="សួស្តី",
            status=SegmentStatus.OK,
            audio_path=str(clip),
        )
    ]

    out_mp4 = tmp_path / "edited.mp4"
    progress_vals: list[int] = []
    res = render_edited_mp4(
        video_path=str(src_mp4),
        segments=segs,
        output_mp4_path=str(out_mp4),
        options=VideoEditOptions(
            playback_speed=1.25,
            trim_start_seconds=0.2,
            trim_end_seconds=2.6,
            original_volume=10,
            dub_volume=100,
            mute_original=False,
            burn_subtitles=True,
            normalize_audio=True,
        ),
        on_progress=lambda pct, _msg: progress_vals.append(pct),
    )
    assert Path(res.output_path).is_file()
    assert res.burned_subtitles is True
    assert progress_vals[-1] == 100


def test_long_video_chunk_overlap_dedup_and_single_model_reuse(tmp_path: Path, monkeypatch) -> None:
    existing = [
        Segment(index=1, start_seconds=0.5, end_seconds=4.0, original_text="第一句话。"),
        Segment(index=2, start_seconds=8.0, end_seconds=11.0, original_text="我们走吧", confidence=0.85),
    ]
    incoming = [
        Segment(
            index=1,
            start_seconds=8.1,
            end_seconds=11.4,
            original_text="我们走吧，别回头。",
            confidence=0.93,
            words=[{"word": "我们走吧", "start": 8.1, "end": 10.0}],
        ),
        Segment(index=2, start_seconds=12.0, end_seconds=15.0, original_text="快点离开这里。"),
    ]
    merged = deduplicate_overlap_segments(existing, incoming)
    assert len(merged) == 3
    assert [s.index for s in merged] == [1, 2, 3]
    assert merged[1].original_text == "我们走吧，别回头。"
    assert merged[1].confidence == pytest.approx(0.93)
    assert merged[2].original_text == "快点离开这里。"

    repo = ProjectRepository(db_path=tmp_path / "overlap.db", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Overlap Drama", source_type="video", source_path="overlap.mp4")

    wav_path = Path(proj.workspace_dir) / "extracted_16k_mono.wav"
    _write_tone_wav(wav_path, duration_sec=22.0, sample_rate=16000, channels=1)

    chunks = list(iter_wav_chunks(str(wav_path), chunk_seconds=10, overlap_seconds=2.0))
    assert len(chunks) == 3
    # Chunk 0 carries 10s + 2s overlap = 12s worth of samples
    assert len(chunks[0][3]) == 12 * 16000
    assert chunks[1][2] == pytest.approx(10.0)

    monkeypatch.setattr(
        "services.long_video_pipeline.extract_audio_to_wav",
        lambda _src, dst: Path(dst).write_bytes(wav_path.read_bytes()) or dst,
    )

    load_count = 0

    class SingleReuseModel:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, _audio, batch_size: int = 4, **_kw):
            self.calls += 1
            idx = self.calls
            if idx == 1:
                segs = [
                    SimpleNamespace(start=1.0, end=3.0, text="开场白。", avg_logprob=-0.1, words=[]),
                    SimpleNamespace(start=9.0, end=11.0, text="边界重复台词", avg_logprob=-0.2, words=[]),
                ]
            elif idx == 2:
                segs = [
                    SimpleNamespace(start=-1.0 + 0.0 if False else 0.0, end=1.1, text="边界重复台词。", avg_logprob=-0.15, words=[]),
                    SimpleNamespace(start=4.0, end=6.0, text="第二段台词。", avg_logprob=-0.12, words=[]),
                ]
            else:
                segs = [SimpleNamespace(start=0.5, end=1.8, text="结尾台词。", avg_logprob=-0.08, words=[])]
            return iter(segs), SimpleNamespace(language="zh", language_probability=0.98, duration=12.0)

    def count_once_loader(*_a, **_kw):
        nonlocal load_count
        load_count += 1
        return SingleReuseModel()

    monkeypatch.setattr("services.long_video_pipeline._load_whisper_model", count_once_loader)

    result = transcribe_video_resumable(
        video_path="overlap.mp4",
        workspace_dir=proj.workspace_dir,
        model_size="large-v3-turbo",
        language_label="Chinese",
        chunk_seconds=10,
        overlap_seconds=2.0,
        batch_size=4,
        repo=repo,
        project_id=proj.id,
    )
    assert load_count == 1  # Model loaded once across all 3 chunks!
    texts = [s.original_text for s in result.segments]
    assert len(result.segments) == 4
    assert sum(1 for t in texts if "边界重复台词" in t) == 1
    persisted = repo.load_segments(proj.id)
    assert len(persisted) == len(result.segments)
    assert persisted[0].confidence is not None
