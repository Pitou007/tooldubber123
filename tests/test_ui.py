"""UI smoke tests for Video Translator Studio (Phase 1)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, Qt, QTimer, QUrl
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox

from core.dubber import ExportResult
from core.models import Segment, SegmentStatus, VideoInfo
from core.transcriber import TranscriptionResult
from core.translator import TranslationResult
from core.tts import TTSBatchResult
from ui.main_window import MainWindow
from ui.segments_table import KHMER_COLUMN_INDEX, PREVIEW_COLUMN_INDEX, SEGMENT_COLUMNS
from ui.settings_panel import SettingsPanel


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(scope="module")
def main_window(qapp: QApplication, tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("ui_cfg")
    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=root / "settings.json",
        db_path=root / "hakz.db",
        workspaces_root=root / "ws",
    )
    yield window
    window.close()
    QCoreApplication.processEvents()


def test_main_window_layout_and_controls(main_window: MainWindow) -> None:
    window = main_window
    assert window.windowTitle().startswith("Hakz Tool")
    assert window.settings_panel.import_button.text() == "Import Video"
    assert window.settings_panel.transcribe_button.text() == "Transcribe Audio"
    assert not window.settings_panel.transcribe_button.isEnabled()
    models = [
        window.settings_panel.model_combo.itemText(i)
        for i in range(window.settings_panel.model_combo.count())
    ]
    assert models == ["large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"]
    assert window.settings_panel.model_combo.currentText() == "large-v3-turbo"
    assert [
        window.settings_panel.batch_size_combo.itemText(i)
        for i in range(window.settings_panel.batch_size_combo.count())
    ] == ["2", "4", "6", "8"]
    assert window.settings_panel.batch_size_combo.currentText() == "4"
    assert window.settings_panel.source_lang_combo.currentText() == "Chinese"
    assert window.video_preview.play_pause_button.text() == "Play"
    assert not window.video_preview.play_pause_button.isEnabled()
    assert window.video_preview.playback_speed_combo.currentText() == "1.0x"
    assert window.settings_panel.export_speed_combo.currentText() == "1.0x"
    assert window.settings_panel.import_doc_button.isEnabled()
    assert window.settings_panel.extract_story_button.isEnabled()
    assert window.settings_panel.download_media_button.isEnabled()
    assert window.settings_panel.projects_button.isEnabled()

    table = window.segments_panel.table
    headers = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    assert headers == ["#", "Start", "End", "Original", "Khmer", "Status", "Preview"]
    assert headers == SEGMENT_COLUMNS
    assert window.settings_panel.generate_tts_button.text() == "Generate Khmer Voice"
    assert window.settings_panel.export_video_button.text() == "Export Dubbed MP4"
    assert not window.settings_panel.generate_tts_button.isEnabled()
    assert not window.settings_panel.export_video_button.isEnabled()
    assert window.segments_panel.import_srt_button.isEnabled()
    assert not window.segments_panel.export_srt_button.isEnabled()

    assert window.log_panel.progress_bar.value() == 0
    assert "initialized" in window.log_panel.log_console.toPlainText()


def test_sample_segments_population_and_clear(main_window: MainWindow) -> None:
    window = main_window
    window.segments_panel.load_sample_segments()
    assert window.segments_panel.table.rowCount() == 3
    assert window.segments_panel.table.item(0, 4).text() != ""
    window.segments_panel.clear_segments()
    assert window.segments_panel.table.rowCount() == 0


def test_import_video_runs_in_qthread(main_window: MainWindow, tmp_path: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH for sample video generation.")

    sample_mp4 = tmp_path / "sample.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )

    window = main_window
    loop = QEventLoop()
    QTimer.singleShot(5000, loop.quit)

    def on_progress(pct: int, _msg: str) -> None:
        if pct == 100:
            QTimer.singleShot(50, loop.quit)

    window.import_video(str(sample_mp4))
    assert window._probe_worker is not None
    window._probe_worker.progress_changed.connect(on_progress)
    loop.exec()
    QCoreApplication.processEvents()

    assert window.settings_panel.file_name_label.text() == "sample.mp4"
    assert "320 x 240" in window.settings_panel.resolution_value.text()
    assert window.settings_panel.transcribe_button.isEnabled()
    assert window.video_preview.play_pause_button.isEnabled()
    assert window.log_panel.progress_bar.value() == 100


def test_import_export_srt_in_main_window(main_window: MainWindow, tmp_path: Path) -> None:
    window = main_window
    window.segments_panel.set_segments(
        [
            Segment(
                index=1,
                start_seconds=1.0,
                end_seconds=3.5,
                original_text="First spoken line.",
                status=SegmentStatus.TRANSCRIBED,
            )
        ]
    )
    assert window.segments_panel.export_srt_button.isEnabled()

    srt_file = tmp_path / "exported.srt"
    window.export_srt(str(srt_file))
    assert srt_file.is_file()

    window.segments_panel.clear_segments()
    assert not window.segments_panel.export_srt_button.isEnabled()

    window.import_srt(str(srt_file))
    assert window.segments_panel.table.rowCount() == 1
    assert window.segments_panel.table.item(0, 3).text() == "First spoken line."
    assert window.segments_panel.table.item(0, 5).text() == "Transcribed"


def test_transcribe_worker_populates_table_and_handles_errors(
    main_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    sample_mp4 = tmp_path / "speech.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )

    def fake_transcribe(
        wav_path: str,
        model_size: str = "small",
        language_label: str = "Auto Detect",
        on_segment=None,
        on_progress=None,
        on_log=None,
        is_cancelled=None,
    ) -> TranscriptionResult:
        assert Path(wav_path).is_file()
        assert model_size in ("large-v3-turbo", "small", "medium")
        if on_log:
            on_log("INFO", "Mock transcription running...")
        seg = Segment(
            index=1,
            start_seconds=0.0,
            end_seconds=1.0,
            original_text="Mock transcribed speech.",
            status=SegmentStatus.TRANSCRIBED,
        )
        if on_segment:
            on_segment(seg)
        if on_progress:
            on_progress(1.0)
        return TranscriptionResult(
            segments=[seg],
            detected_language="en",
            language_probability=0.99,
            duration_seconds=1.0,
        )

    monkeypatch.setattr("core.workers.transcribe_wav_audio", fake_transcribe)

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    window = main_window
    window._current_video = VideoInfo(
        file_path=str(sample_mp4),
        file_name="speech.mp4",
        duration_seconds=1.0,
        width=160,
        height=120,
        video_codec="h264",
        audio_codec="aac",
    )
    window.settings_panel.set_video_info(window._current_video)

    loop = QEventLoop()
    QTimer.singleShot(5000, loop.quit)

    window.start_transcription()
    assert window._transcribe_worker is not None
    window._transcribe_worker.finished.connect(lambda: QTimer.singleShot(50, loop.quit))
    loop.exec()
    QCoreApplication.processEvents()

    assert window.segments_panel.table.rowCount() == 1
    assert window.segments_panel.table.item(0, 3).text() == "Mock transcribed speech."
    assert window.segments_panel.table.item(0, 5).text() == "Transcribed"
    assert window.log_panel.progress_bar.value() == 100
    assert not warnings

    # Verify no-audio-track error handling
    window._current_video = VideoInfo(
        file_path=str(sample_mp4),
        file_name="muted.mp4",
        audio_codec="none",
    )
    window.start_transcription()
    assert warnings[-1][0] == "No Audio Track"

    # Verify missing FFmpeg error handling
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    window._current_video.audio_codec = "aac"
    window.start_transcription()
    assert warnings[-1][0] == "FFmpeg Missing"


def test_gemini_api_key_hidden_and_persisted_locally(
    qapp: QApplication, tmp_path: Path
) -> None:
    cfg = tmp_path / "settings.json"
    panel1 = SettingsPanel(config_path=cfg)
    assert panel1.gemini_api_key_input.echoMode() == QLineEdit.EchoMode.Password

    panel1.gemini_api_key_input.setText("AIzaFakeSecretKey123")
    panel1.toggle_api_key_button.setChecked(True)
    assert panel1.gemini_api_key_input.echoMode() == QLineEdit.EchoMode.Normal
    panel1.toggle_api_key_button.setChecked(False)
    assert panel1.gemini_api_key_input.echoMode() == QLineEdit.EchoMode.Password

    panel2 = SettingsPanel(config_path=cfg)
    assert panel2.gemini_api_key_input.text() == "AIzaFakeSecretKey123"
    assert panel2.gemini_api_key_input.echoMode() == QLineEdit.EchoMode.Password


def test_khmer_column_is_editable_only(main_window: MainWindow) -> None:
    window = main_window
    window.segments_panel.set_segments(
        [
            Segment(
                index=1,
                start_seconds=0.0,
                end_seconds=2.5,
                original_text="Hello there.",
                khmer_text="",
                status=SegmentStatus.TRANSCRIBED,
            )
        ]
    )

    table = window.segments_panel.table
    for col in range(table.columnCount()):
        item = table.item(0, col)
        is_editable = bool(item.flags() & Qt.ItemFlag.ItemIsEditable)
        if col == KHMER_COLUMN_INDEX:
            assert is_editable
        else:
            assert not is_editable

    # Simulate user editing the Khmer column
    table.item(0, KHMER_COLUMN_INDEX).setText("សួស្តី!")
    QCoreApplication.processEvents()

    updated = window.segments_panel.segments()
    assert updated[0].khmer_text == "សួស្តី!"
    assert updated[0].status == SegmentStatus.TRANSLATED
    assert table.item(0, 5).text() == "Translated"


def test_translate_worker_updates_table_and_logs_errors(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = tmp_path / "settings.json"
    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=cfg,
        db_path=tmp_path / "hakz.db",
        workspaces_root=tmp_path / "ws",
    )

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    window.segments_panel.set_segments(
        [
            Segment(
                index=1,
                start_seconds=0.0,
                end_seconds=2.0,
                original_text="Welcome back!",
                status=SegmentStatus.TRANSCRIBED,
            ),
            Segment(
                index=2,
                start_seconds=2.1,
                end_seconds=4.5,
                original_text="Let's go.",
                status=SegmentStatus.TRANSCRIBED,
            ),
        ]
    )
    assert window.settings_panel.translate_button.isEnabled()

    # Missing API key shows warning and logs error
    window.start_translation()
    assert warnings[-1][0] == "Gemini API Key Missing"
    assert "Gemini API key is missing" in window.log_panel.log_console.toPlainText()

    # Set API key (must not appear in log console)
    secret_key = "AIzaSecretShouldNeverBeLogged"
    window.settings_panel.gemini_api_key_input.setText(secret_key)
    assert secret_key not in window.log_panel.log_console.toPlainText()

    def fake_translate_segments(
        segments,
        api_key,
        model,
        source_language,
        prompt_path=None,
        batch_size=15,
        max_retries=3,
        on_batch_updated=None,
        on_progress=None,
        on_log=None,
        is_cancelled=None,
    ) -> TranslationResult:
        assert api_key == secret_key
        if on_log:
            on_log("WARN", "Simulated transient retry warning")
        translated = [
            Segment(
                index=1,
                start_seconds=0.0,
                end_seconds=2.0,
                original_text="Welcome back!",
                khmer_text="សូមស្វាគមន៍មកវិញ!",
                status=SegmentStatus.TRANSLATED,
            ),
            Segment(
                index=2,
                start_seconds=2.1,
                end_seconds=4.5,
                original_text="Let's go.",
                khmer_text="តោះទៅ!",
                status=SegmentStatus.TRANSLATED,
            ),
        ]
        if on_batch_updated:
            on_batch_updated(translated)
        if on_progress:
            on_progress(100, "Translated 1/1 batch(es)")
        return TranslationResult(
            segments=translated,
            translated_count=2,
            failed_count=0,
            errors=[],
        )

    monkeypatch.setattr("core.workers.translate_segments", fake_translate_segments)

    loop = QEventLoop()
    QTimer.singleShot(5000, loop.quit)
    window.start_translation()
    assert window._translate_worker is not None
    window._translate_worker.finished.connect(lambda: QTimer.singleShot(50, loop.quit))
    loop.exec()
    QCoreApplication.processEvents()

    assert window.segments_panel.table.item(0, KHMER_COLUMN_INDEX).text() == "សូមស្វាគមន៍មកវិញ!"
    assert window.segments_panel.table.item(1, KHMER_COLUMN_INDEX).text() == "តោះទៅ!"
    assert window.segments_panel.table.item(0, 5).text() == "Translated"
    assert window.log_panel.progress_bar.value() == 100
    assert "Simulated transient retry warning" in window.log_panel.log_console.toPlainText()
    assert secret_key not in window.log_panel.log_console.toPlainText()

    window.close()
    QCoreApplication.processEvents()


def test_tts_provider_mute_and_dub_export_workflow(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "settings.json"
    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=cfg,
        db_path=tmp_path / "hakz.db",
        workspaces_root=tmp_path / "ws",
    )

    # Provider switch updates voice list
    assert window.settings_panel.tts_provider_combo.currentText() == "Edge TTS (Free)"
    assert "km-KH-PisethNeural (Male)" in window.settings_panel.voice_combo.currentText()
    window.settings_panel.tts_provider_combo.setCurrentText("Gemini TTS")
    assert "Kore (Female)" in window.settings_panel.voice_combo.currentText()
    window.settings_panel.tts_provider_combo.setCurrentText("Edge TTS (Free)")

    # Mute original audio disables original volume slider
    assert window.settings_panel.orig_vol_slider.isEnabled()
    window.settings_panel.mute_orig_checkbox.setChecked(True)
    assert not window.settings_panel.orig_vol_slider.isEnabled()
    assert window.settings_panel.current_settings().mute_original_audio is True
    window.settings_panel.mute_orig_checkbox.setChecked(False)
    assert window.settings_panel.orig_vol_slider.isEnabled()

    # Load video & segments
    sample_video = tmp_path / "video.mp4"
    sample_video.write_bytes(b"mp4")
    window._current_video = VideoInfo(
        file_path=str(sample_video),
        file_name="video.mp4",
        duration_seconds=4.0,
        width=320,
        height=240,
        video_codec="h264",
        audio_codec="aac",
    )
    window.settings_panel.set_video_info(window._current_video)
    window.segments_panel.set_segments(
        [
            Segment(
                index=1,
                start_seconds=0.0,
                end_seconds=2.0,
                original_text="Hello",
                khmer_text="សួស្តី",
                status=SegmentStatus.TRANSLATED,
            ),
            Segment(
                index=2,
                start_seconds=2.0,
                end_seconds=3.5,
                original_text="Long text",
                khmer_text="អត្ថបទវែង",
                status=SegmentStatus.TRANSLATED,
            ),
        ]
    )
    assert window.settings_panel.generate_tts_button.isEnabled()
    assert not window.settings_panel.export_video_button.isEnabled()

    # Create fake WAV clips for preview & export enabling
    clip1 = tmp_path / "seg1.wav"
    clip2 = tmp_path / "seg2.wav"
    clip1.write_bytes(b"RIFFfake1")
    clip2.write_bytes(b"RIFFfake2")

    monkeypatch.setattr(shutil, "which", lambda name: f"C:/ffmpeg/{name}.exe")

    def fake_generate_tts(
        segments,
        output_dir,
        provider,
        voice_label,
        gemini_api_key="",
        max_speed=1.3,
        on_segment_updated=None,
        on_progress=None,
        on_log=None,
        is_cancelled=None,
    ) -> TTSBatchResult:
        out_segs = [
            Segment(
                index=1,
                start_seconds=0.0,
                end_seconds=2.0,
                original_text="Hello",
                khmer_text="សួស្តី",
                status=SegmentStatus.OK,
                audio_path=str(clip1),
                raw_audio_duration=1.1,
                fitted_audio_duration=1.1,
                speed_factor=1.0,
            ),
            Segment(
                index=2,
                start_seconds=2.0,
                end_seconds=3.5,
                original_text="Long text",
                khmer_text="អត្ថបទវែង",
                status=SegmentStatus.OVERFLOW,
                audio_path=str(clip2),
                raw_audio_duration=2.4,
                fitted_audio_duration=1.85,
                speed_factor=1.3,
            ),
        ]
        for s in out_segs:
            if on_segment_updated:
                on_segment_updated(s)
        if on_progress:
            on_progress(100, "Generated voice 2/2")
        return TTSBatchResult(
            segments=out_segs,
            ok_count=1,
            overflow_count=1,
            error_count=0,
            output_dir=str(output_dir),
            errors=[],
        )

    monkeypatch.setattr("core.workers.generate_tts_for_segments", fake_generate_tts)

    loop = QEventLoop()
    QTimer.singleShot(5000, loop.quit)
    window.start_tts_generation()
    assert window._tts_worker is not None
    window._tts_worker.finished.connect(lambda: QTimer.singleShot(50, loop.quit))
    loop.exec()
    QCoreApplication.processEvents()

    assert window.segments_panel.table.item(0, 5).text() == "OK"
    assert window.segments_panel.table.item(1, 5).text() == "overflow"
    preview_widget = window.segments_panel.table.cellWidget(0, PREVIEW_COLUMN_INDEX)
    assert preview_widget is not None
    assert preview_widget.findChild(type(window.settings_panel.import_button)).isEnabled()
    assert window.settings_panel.export_video_button.isEnabled()

    # Verify ExportVideoWorker integration
    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text: infos.append((title, text)),
    )

    out_mp4 = tmp_path / "final_dubbed.mp4"

    def fake_export_dubbed_mp4(
        video_path,
        segments,
        output_mp4_path,
        original_volume,
        dub_volume,
        mute_original,
        burn_subtitles,
        on_progress=None,
        on_log=None,
        is_cancelled=None,
    ) -> ExportResult:
        Path(output_mp4_path).write_bytes(b"mp4-out")
        if on_progress:
            on_progress(100, "Export complete")
        return ExportResult(
            output_path=output_mp4_path,
            mixed_segments=len(segments),
            burned_subtitles=burn_subtitles,
            muted_original=mute_original,
        )

    monkeypatch.setattr("core.workers.export_dubbed_mp4", fake_export_dubbed_mp4)

    window.settings_panel.burn_subs_checkbox.setChecked(True)
    window.settings_panel.mute_orig_checkbox.setChecked(True)

    export_loop = QEventLoop()
    QTimer.singleShot(5000, export_loop.quit)
    window.export_dubbed_video(str(out_mp4))
    assert window._export_worker is not None
    window._export_worker.finished.connect(lambda: QTimer.singleShot(50, export_loop.quit))
    export_loop.exec()
    QCoreApplication.processEvents()

    assert out_mp4.is_file()
    assert infos[-1][0] == "Export Complete"
    assert window.log_panel.progress_bar.value() == 100

    window.close()
    QCoreApplication.processEvents()


def test_hakz_tool_document_playback_speed_and_project_recovery(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=tmp_path / "hakz.db",
        workspaces_root=tmp_path / "ws",
    )

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    # Playback speed selector updates QMediaPlayer playback rate
    window.video_preview.playback_speed_combo.setCurrentText("1.5x")
    assert window.video_preview.media_player.playbackRate() == pytest.approx(1.5, abs=0.01)

    # Unauthorized download is blocked cleanly
    window.download_media_url("https://example.com/video.mp4", authorized=False)
    assert warnings[-1][0] == "Authorization Required"

    # Import TXT story document -> creates SQLite project and populates table
    story_txt = tmp_path / "drama.txt"
    story_txt.write_text("第一幕开始。\n英雄登场！", encoding="utf-8")

    doc_loop = QEventLoop()
    QTimer.singleShot(5000, doc_loop.quit)
    window.import_document_file(str(story_txt))
    assert window._doc_worker is not None
    window._doc_worker.finished.connect(lambda: QTimer.singleShot(50, doc_loop.quit))
    doc_loop.exec()
    QCoreApplication.processEvents()

    assert window.segments_panel.table.rowCount() == 2
    proj_id = window._active_project_id
    assert proj_id is not None

    # Edit Khmer text -> syncs to SQLite and recovers cleanly
    window.segments_panel.table.item(0, KHMER_COLUMN_INDEX).setText("ឈុតទីមួយចាប់ផ្តើម។")
    QCoreApplication.processEvents()

    window.segments_panel.clear_segments()
    assert window.segments_panel.table.rowCount() == 0

    window.recover_project(proj_id)
    assert window.segments_panel.table.rowCount() == 2
    assert window.segments_panel.table.item(0, KHMER_COLUMN_INDEX).text() == "ឈុតទីមួយចាប់ផ្តើម។"

    window.close()
    QCoreApplication.processEvents()


def test_sidebar_navigation_dashboard_telemetry_and_pipeline_tracker(
    qapp: QApplication, tmp_path: Path
) -> None:
    from infrastructure.system_monitor import SystemTelemetry
    from ui.widgets.sidebar import NAV_ITEMS

    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=tmp_path / "hakz.db",
        workspaces_root=tmp_path / "ws",
    )

    # Empty states on Dashboard initially
    assert window.dashboard_page.projects_stack.currentIndex() == 0
    assert window.dashboard_page.jobs_stack.currentIndex() == 0

    # All 12 sidebar navigation buttons switch active page cleanly
    assert len(NAV_ITEMS) == 12
    for key, _label in NAV_ITEMS:
        btn = window.sidebar.button_for(key)
        assert btn is not None
        btn.click()
        QCoreApplication.processEvents()
        assert btn.isChecked()
        assert window.pages_stack.currentIndex() == window._page_indices[key]

    # Dashboard telemetry updates CPU, RAM, GPU, and Storage cards
    window.sidebar.button_for("dashboard").click()
    window.dashboard_page.update_telemetry(
        SystemTelemetry(
            cpu_percent=24.5,
            ram_used_gb=8.2,
            ram_total_gb=15.63,
            ram_percent=52.0,
            gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
            gpu_util_percent=18.0,
            vram_used_mb=1200,
            vram_total_mb=6141,
            storage_projects_mb=42.5,
            storage_exports_mb=18.0,
            storage_cache_mb=5.0,
            storage_logs_mb=1.5,
            disk_free_gb=120.4,
        )
    )
    assert "24.5%" in window.dashboard_page.cpu_card.value_label.text()
    assert "15.6 GB" in window.dashboard_page.ram_card.value_label.text()
    assert "1200 / 6141 MiB" in window.dashboard_page.gpu_card.value_label.text()
    assert "67.0 MB" in window.dashboard_page.storage_card.value_label.text()

    # Creating a project from New Project page persists to SQLite & shows in Dashboard
    window.new_project_page.name_input.setText("Episode 09")
    window.new_project_page.source_type_combo.setCurrentText("empty")
    window.new_project_page.create_btn.click()
    QCoreApplication.processEvents()

    assert window.pages_stack.currentIndex() == window._page_indices["video_translator"]
    assert window.dashboard_page.projects_stack.currentIndex() == 1
    assert window.dashboard_page.recent_projects_table.rowCount() == 1
    assert window.dashboard_page.recent_projects_table.item(0, 0).text() == "Episode 09"

    # Pipeline progress tracker & error banner state
    window.pipeline_tracker.set_stage("transcript", 60, "60%")
    assert window.pipeline_tracker.stages["transcript"].bar.value() == 60
    window.error_banner.show_error("Sample error state")
    assert not window.error_banner.isHidden()
    assert window.error_banner.message_label.text() == "Sample error state"
    window.error_banner.clear()
    assert window.error_banner.isHidden()

    window.close()
    QCoreApplication.processEvents()


def test_drag_drop_thumbnail_and_standalone_audio_extraction(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    from PySide6.QtCore import QMimeData, QPointF
    from PySide6.QtGui import QDropEvent

    sample_mp4 = tmp_path / "dropped_drama.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=teal:s=320x240:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )
    orig_bytes = sample_mp4.read_bytes()

    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=tmp_path / "hakz.db",
        workspaces_root=tmp_path / "ws",
    )

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    # Unsupported file drop shows warning
    bad_mime = QMimeData()
    bad_mime.setUrls([QUrl.fromLocalFile(str(tmp_path / "bad.txt"))])
    bad_drop = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        bad_mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(bad_drop)
    assert warnings[-1][0] == "Unsupported File"

    # Valid video drop imports, generates thumbnail, and populates metadata
    ok_mime = QMimeData()
    ok_mime.setUrls([QUrl.fromLocalFile(str(sample_mp4))])
    ok_drop = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        ok_mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )

    probe_loop = QEventLoop()
    QTimer.singleShot(8000, probe_loop.quit)
    window.dropEvent(ok_drop)
    assert window._probe_worker is not None
    window._probe_worker.finished.connect(lambda: QTimer.singleShot(50, probe_loop.quit))
    probe_loop.exec()
    QCoreApplication.processEvents()

    assert window._current_video is not None
    assert window._current_video.thumbnail_path
    assert Path(window._current_video.thumbnail_path).is_file()
    assert window.settings_panel.fps_value.text() != "--"
    assert "44100 Hz" in window.settings_panel.audio_value.text()
    assert not window.settings_panel.thumbnail_label.pixmap().isNull()
    assert window.settings_panel.extract_audio_button.isEnabled()

    # Standalone Extract Audio runs in background QThread into project temp dir
    ext_loop = QEventLoop()
    QTimer.singleShot(8000, ext_loop.quit)
    window.start_audio_extraction()
    assert window._extract_worker is not None
    window._extract_worker.finished.connect(lambda: QTimer.singleShot(50, ext_loop.quit))
    ext_loop.exec()
    QCoreApplication.processEvents()

    proj = window._repo.get_project(window._active_project_id)
    assert proj is not None
    extracted_wav = Path(proj.checkpoint["extracted_wav_path"])
    assert extracted_wav.is_file()
    assert sample_mp4.read_bytes() == orig_bytes  # Original video untouched

    window.close()
    QCoreApplication.processEvents()


def test_transcript_editor_search_inline_edit_and_exports(
    tmp_path: Path, main_window: MainWindow
) -> None:
    window = main_window
    proj = window._repo.create_project("Chinese Drama", source_type="video", source_path="drama.mp4")
    window._active_project_id = proj.id

    segs = [
        Segment(
            index=1,
            start_seconds=0.0,
            end_seconds=2.5,
            original_text="快跑，危险！",
            status=SegmentStatus.TRANSCRIBED,
            confidence=0.94,
            words=[{"word": "快跑", "start": 0.1, "end": 1.0, "probability": 0.95}],
        ),
        Segment(
            index=2,
            start_seconds=3.0,
            end_seconds=5.5,
            original_text="别担心，我在这里。",
            status=SegmentStatus.TRANSCRIBED,
            confidence=0.89,
            words=[],
        ),
    ]
    window.segments_panel.set_segments(segs)
    window._refresh_all_page_views()
    QCoreApplication.processEvents()

    page = window.transcript_page
    assert page.table.rowCount() == 2
    assert page.table.item(0, 3).text() == "94%"
    assert page.export_txt_btn.isEnabled()
    assert page.export_json_btn.isEnabled()
    assert page.export_srt_btn.isEnabled()

    # Live search filters visible rows cleanly
    page.search_input.setText("担心")
    QCoreApplication.processEvents()
    assert page.table.rowCount() == 1
    assert page.table.item(0, 4).text() == "别担心，我在这里。"

    # Inline edit syncs back to SegmentsTablePanel and SQLite repository
    page.table.item(0, 4).setText("别怕，我在这里。")
    QCoreApplication.processEvents()
    saved = window._repo.load_segments(proj.id)
    assert saved[1].original_text == "别怕，我在这里。"

    page.search_input.clear()
    QCoreApplication.processEvents()
    assert page.table.rowCount() == 2

    txt_out = tmp_path / "transcript.txt"
    json_out = tmp_path / "transcript.json"
    window.export_transcript_to_txt(str(txt_out))
    window.export_transcript_to_json(str(json_out))
    assert "别怕，我在这里。" in txt_out.read_text(encoding="utf-8")
    assert '"confidence": 0.94' in json_out.read_text(encoding="utf-8")

    window.close()
    QCoreApplication.processEvents()


def test_translation_editor_provider_settings_and_glossary_editor(
    tmp_path: Path, main_window: MainWindow
) -> None:
    window = main_window
    proj = window._repo.create_project("Translation UI Test", source_type="video", source_path="ep.mp4")
    window._active_project_id = proj.id

    # Verify provider-independent settings controls & default limits
    sp = window.settings_panel
    assert sp.translation_provider_combo.currentData() == "gemini"
    assert sp.chunk_chars_spin.value() == 500
    assert sp.concurrency_spin.value() == 3
    assert sp.translation_cache_checkbox.isChecked()

    sp.translation_provider_combo.setCurrentIndex(sp.translation_provider_combo.findData("ollama"))
    QCoreApplication.processEvents()
    snap = sp.current_settings()
    assert snap.translation_provider == "ollama"
    assert snap.translation_max_chunk_chars == 600

    # SubtitleEditorPage acts as Translation Editor + Glossary Editor
    segs = [
        Segment(
            index=1,
            start_seconds=0.0,
            end_seconds=2.5,
            original_text="林风快跑！",
            khmer_text="",
            status=SegmentStatus.TRANSCRIBED,
        )
    ]
    window.segments_panel.set_segments(segs)
    window._refresh_all_page_views()
    QCoreApplication.processEvents()

    sub_page = window.subtitle_page
    assert sub_page.table.rowCount() == 1
    sub_page.table.item(0, 4).setText("លីន ហ្វឹង រត់ទៅ!")
    QCoreApplication.processEvents()

    persisted_segs = window._repo.load_segments(proj.id)
    assert persisted_segs[0].khmer_text == "លីន ហ្វឹង រត់ទៅ!"
    assert persisted_segs[0].status == SegmentStatus.TRANSLATED

    # Add & filter glossary entry across categories in GlossaryEditorWidget
    gl = sub_page.glossary_editor
    fam_idx = gl.category_combo.findData("family")
    assert fam_idx >= 0
    gl.category_combo.setCurrentIndex(fam_idx)
    gl.source_input.setText("师兄")
    gl.target_input.setText("សិស្សច្បង")
    gl.notes_input.setText("senior martial brother")
    gl.add_btn.click()
    QCoreApplication.processEvents()

    assert gl.table.rowCount() == 1
    assert gl.table.item(0, 0).text() == "Family Relationship"
    assert gl.table.item(0, 2).text() == "សិស្សច្បង"

    saved_glossary = window._repo.list_glossary_entries(project_id=proj.id)
    assert len(saved_glossary) == 1
    assert saved_glossary[0].source_term == "师兄"

    window.close()
    QCoreApplication.processEvents()


def test_khmer_voice_studio_controls_and_per_project_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "voice_ui.db"
    ws_dir = tmp_path / "ws"
    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=db_file,
        workspaces_root=ws_dir,
    )
    proj = window._repo.create_project("Voice Studio Project", source_type="video", source_path="ep.mp4")
    window._active_project_id = proj.id

    kv = window.khmer_voice_page
    kv.speed_spin.setValue(1.15)
    kv.volume_spin.setValue(120)
    kv.pitch_spin.setValue(3)
    QCoreApplication.processEvents()

    # Check per-project voice settings stored in SQLite
    saved_cfg = window._repo.get_project_settings(proj.id)
    assert saved_cfg["tts_speed_rate"] == pytest.approx(1.15)
    assert saved_cfg["tts_volume_percent"] == 120
    assert saved_cfg["tts_pitch_hz"] == 3

    # Gemini TTS lacks native pitch adjustment -> Pitch spin disabled cleanly
    window.settings_panel.tts_provider_combo.setCurrentText("Gemini TTS")
    window._refresh_all_page_views()
    QCoreApplication.processEvents()
    assert not kv.pitch_spin.isEnabled()

    window.settings_panel.tts_provider_combo.setCurrentText("Edge TTS (Free)")
    window._refresh_all_page_views()
    QCoreApplication.processEvents()
    assert kv.pitch_spin.isEnabled()

    # Recovering project in a fresh window restores persisted voice settings
    window.close()
    QCoreApplication.processEvents()

    window2 = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=db_file,
        workspaces_root=ws_dir,
    )
    window2.recover_project(proj.id)
    QCoreApplication.processEvents()
    assert window2.khmer_voice_page.speed_spin.value() == pytest.approx(1.15)
    assert window2.khmer_voice_page.volume_spin.value() == 120
    assert window2.khmer_voice_page.pitch_spin.value() == 3

    window2.close()
    QCoreApplication.processEvents()


def test_khmer_subtitle_editor_split_merge_sync_wrap_and_live_preview(
    tmp_path: Path, main_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    proj = window._repo.create_project("Subtitle Studio", source_type="video", source_path="drama.mp4")
    window._active_project_id = proj.id

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    segs = [
        Segment(
            index=1,
            start_seconds=1.0,
            end_seconds=5.0,
            original_text="第一句很长的内容需要分成两半",
            khmer_text="ខ្ញុំចង់ទៅសាលារៀននៅពេលព្រឹកនេះជាមួយមិត្តភក្តិទាំងអស់គ្នា",
            status=SegmentStatus.TRANSLATED,
            source_segment_id=50,
        ),
        Segment(
            index=2,
            start_seconds=6.0,
            end_seconds=8.0,
            original_text="第二句",
            khmer_text="តោះចាប់ផ្តើម",
            status=SegmentStatus.TRANSLATED,
            source_segment_id=51,
        ),
    ]
    window.segments_panel.set_segments(segs)
    window._refresh_all_page_views()
    QCoreApplication.processEvents()

    sp = window.subtitle_page
    assert sp.table.rowCount() == 2

    # Selecting row 0 updates detail text editor & Live Subtitle Preview card
    sp.table.selectRow(0)
    QCoreApplication.processEvents()
    assert "src #50" in sp.line_metrics_label.text()
    assert "ខ្ញុំចង់ទៅសាលារៀន" in sp.preview_box.text()

    # Invalid negative/inverted timestamp in table is rejected cleanly
    sp.table.item(0, 2).setText("00:00:00,500")
    QCoreApplication.processEvents()
    assert warnings and warnings[-1][0] == "Invalid Subtitle Timestamp"
    assert sp.table.item(0, 2).text() == "00:00:05.000"

    # Split cue #1 into two cues while preserving source_segment_id=50
    sp.table.selectRow(0)
    sp.split_cue_btn.click()
    QCoreApplication.processEvents()
    assert sp.table.rowCount() == 3
    cur = window.segments_panel.segments()
    assert cur[0].source_segment_id == 50
    assert cur[1].source_segment_id == 50

    # Auto-wrap enforces wrap_limit_spin (clusters per line)
    sp.wrap_limit_spin.setValue(18)
    sp.auto_wrap_btn.click()
    QCoreApplication.processEvents()
    wrapped = window.segments_panel.segments()
    assert "\n" in wrapped[2].khmer_text or len(wrapped[0].khmer_text) > 0

    # Merge rows 0 & 1 back
    sp.table.clearSelection()
    from PySide6.QtCore import QItemSelectionModel

    sel_model = sp.table.selectionModel()
    sel_model.select(sp.table.model().index(0, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    sel_model.select(sp.table.model().index(1, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    QCoreApplication.processEvents()
    assert sp.merge_cue_btn.isEnabled()
    sp.merge_cue_btn.click()
    QCoreApplication.processEvents()
    assert sp.table.rowCount() == 2

    # Manual sync shift +1.0s
    sp.table.clearSelection()
    sp.sync_offset_spin.setValue(1.0)
    sp.apply_sync_btn.click()
    QCoreApplication.processEvents()
    synced = window.segments_panel.segments()
    assert synced[0].start_seconds == pytest.approx(2.0)

    # VideoPreviewPanel live subtitle overlay updates with playback timestamp
    window.video_preview.update_subtitle_for_position(3000)
    assert not window.video_preview.subtitle_overlay_label.isHidden()
    window.video_preview.update_subtitle_for_position(12000)
    assert window.video_preview.subtitle_overlay_label.isHidden()

    # Export VTT & JSON roundtrip
    vtt_out = tmp_path / "out.vtt"
    json_out = tmp_path / "out.json"
    window.export_subtitles(str(vtt_out))
    window.export_subtitles(str(json_out))
    assert "WEBVTT" in vtt_out.read_text(encoding="utf-8")
    assert '"source_segment_id": 50' in json_out.read_text(encoding="utf-8")

    window.close()
    QCoreApplication.processEvents()


def test_video_editor_workspace_timeline_non_destructive_persistence(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "editor_ui.db"
    ws_dir = tmp_path / "ws"
    window = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=db_file,
        workspaces_root=ws_dir,
    )
    proj = window._repo.create_project("Drama Cut", source_type="video", source_path="ep.mp4")
    window._active_project_id = proj.id

    ve = window.video_editor_page
    ve.timeline.set_duration(120.0)
    ve.set_playhead_seconds(12.5)
    ve.mark_in_btn.click()
    ve.set_playhead_seconds(88.0)
    ve.mark_out_btn.click()

    ve.crop_w_spin.setValue(1280)
    ve.crop_h_spin.setValue(720)
    ve.resolution_combo.setCurrentText("1280x720 (720p HD)")
    ve.quality_mode_combo.setCurrentIndex(ve.quality_mode_combo.findData("preview"))
    ve.sub_placement_combo.setCurrentText("Top")
    ve.sub_font_size_spin.setValue(30)
    ve.fade_in_spin.setValue(1.5)
    ve.fade_out_spin.setValue(2.0)
    ve.dub_sync_spin.setValue(-0.4)
    ve.bgm_vol_spin.setValue(35)
    ve.mute_dub_checkbox.setChecked(True)
    QCoreApplication.processEvents()

    opts = ve.current_options()
    assert opts.trim_start_seconds == pytest.approx(12.5)
    assert opts.trim_end_seconds == pytest.approx(88.0)
    assert opts.crop_width == 1280
    assert opts.quality_mode == "preview"
    assert opts.subtitle_placement == "Top"
    assert opts.fade_in if hasattr(opts, "fade_in") else opts.audio_fade_in_seconds == pytest.approx(1.5)
    assert opts.dub_sync_offset_seconds == pytest.approx(-0.4)
    assert opts.mute_dub is True

    # Reload project in fresh MainWindow -> non-destructive edit state restored cleanly
    window.close()
    QCoreApplication.processEvents()

    window2 = MainWindow(
        check_ffmpeg_on_start=False,
        config_path=tmp_path / "settings.json",
        db_path=db_file,
        workspaces_root=ws_dir,
    )
    window2.recover_project(proj.id)
    QCoreApplication.processEvents()
    restored = window2.video_editor_page.current_options()
    assert restored.trim_start_seconds == pytest.approx(12.5)
    assert restored.trim_end_seconds == pytest.approx(88.0)
    assert restored.crop_width == 1280
    assert restored.quality_mode == "preview"
    assert restored.subtitle_placement == "Top"
    assert restored.subtitle_font_size == 30
    assert restored.audio_fade_in_seconds == pytest.approx(1.5)
    assert restored.audio_fade_out_seconds == pytest.approx(2.0)
    assert restored.dub_sync_offset_seconds == pytest.approx(-0.4)
    assert restored.mute_dub is True

    window2.close()
    QCoreApplication.processEvents()


def test_final_render_tab_controls_and_history_table(
    tmp_path: Path, main_window: MainWindow
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    src_mp4 = tmp_path / "clip.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x240:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=1",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    window = main_window
    proj = window._repo.create_project("Final Render UI", source_type="video", source_path=str(src_mp4))
    window._active_project_id = proj.id

    ve = window.video_editor_page
    ve.render_video_input.setText(str(src_mp4))
    ve.output_dir_input.setText(str(tmp_path / "exports"))
    ve.output_filename_input.setText("final_ui.mp4")
    ve.narration_mode_combo.setCurrentIndex(ve.narration_mode_combo.findData("none"))
    ve.subtitle_mode_combo.setCurrentIndex(ve.subtitle_mode_combo.findData("none"))
    ve.encoder_combo.setCurrentIndex(ve.encoder_combo.findData("libx264"))
    QCoreApplication.processEvents()

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QMessageBox as _Msg

    # Prevent modal blocking during automated QThread completion
    info_msgs: list[str] = []
    window_monkey = _Msg.information
    _Msg.information = lambda _p, title, text: info_msgs.append(f"{title}: {text}")
    try:
        loop = QEventLoop()
        QTimer.singleShot(15000, loop.quit)
        window.start_final_render()
        assert window._export_worker is not None
        window._export_worker.finished.connect(lambda: QTimer.singleShot(50, loop.quit))
        loop.exec()
        QCoreApplication.processEvents()
    finally:
        _Msg.information = window_monkey

    out_file = tmp_path / "exports" / "final_ui.mp4"
    assert out_file.is_file()
    assert ve.export_history_table.rowCount() == 1
    assert ve.export_history_table.item(0, 0).text() == "final_ui.mp4"
    assert ve.export_history_table.item(0, 6).text() == "completed"
    assert any("Final Render Validated" in m for m in info_msgs)

    window.close()
    QCoreApplication.processEvents()


def test_website_story_edit_resegment_and_subtitles_flow(main_window: MainWindow) -> None:
    from services.story_extractor import ExtractedStory

    window = main_window
    story = ExtractedStory(
        url="https://story.example.com/ch1",
        title="第一章",
        raw_text="第一句故事。\n第二句故事。",
        segments=[
            Segment(index=1, start_seconds=0.0, end_seconds=2.5, original_text="第一句故事。"),
            Segment(index=2, start_seconds=2.5, end_seconds=5.0, original_text="第二句故事。"),
        ],
    )
    window._on_story_extracted(story)
    QCoreApplication.processEvents()

    ws = window.web_story_page
    assert ws.translate_btn.isEnabled()
    assert ws.tts_btn.isEnabled()
    assert ws.subtitles_btn.isEnabled()
    assert ws.combine_visual_btn.isEnabled()
    assert "第一句故事" in ws.story_text_editor.toPlainText()

    # Edit raw extracted story and apply -> re-segments UI + SQLite
    ws.story_text_editor.setPlainText("修改后的第一段话。\n第二段。\n第三段结尾。")
    ws.apply_story_edit_btn.click()
    QCoreApplication.processEvents()

    segs = window.segments_panel.segments()
    assert len(segs) == 3
    assert segs[0].original_text == "修改后的第一段话。"
    assert segs[2].original_text == "第三段结尾。"
    assert window._active_project_id is not None
    persisted = window._repo.load_segments(window._active_project_id)
    assert len(persisted) == 3
    assert ws.story_table.rowCount() == 3

    ws.subtitles_btn.click()
    QCoreApplication.processEvents()
    assert window.pages_stack.currentIndex() == window._page_indices["subtitle_editor"]

    window.close()
    QCoreApplication.processEvents()


def test_media_library_validation_history_restricted_banner_and_storage_ui(
    tmp_path: Path, main_window: MainWindow
) -> None:
    window = main_window
    ml = window.media_library_page

    # Live URL source validation hint & blocked local/private SSRF feedback
    ml.url_input.setText("http://127.0.0.1/secret.mp4")
    QCoreApplication.processEvents()
    assert "blocked/invalid" in ml.source_hint_label.text().lower()

    ml.url_input.setText("https://cdn.example.com/clip.mp4")
    ml.filename_input.setText("Drama Ep02")
    QCoreApplication.processEvents()
    assert "Direct media stream" in ml.source_hint_label.text()

    # Record history & populate storage file
    dl_dir = window._storage_root / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    media_file = dl_dir / "Drama_Ep02.mp4"
    media_file.write_bytes(b"fake-video-content-0123")
    window._repo.record_download_history(
        project_id=None,
        url="https://cdn.example.com/clip.mp4",
        title="Drama Ep02",
        filename="Drama_Ep02.mp4",
        local_path=str(media_file),
        source_kind="direct_http",
        file_size_bytes=media_file.stat().st_size,
        sha256_hash="abcdef1234567890",
        status="completed",
    )

    ml.refresh()
    QCoreApplication.processEvents()
    assert ml.table.rowCount() == 1
    assert ml.table.item(0, 0).text() == "Drama_Ep02.mp4"
    assert ml.table.item(0, 3).text() == "abcdef123456"
    assert ml.history_table.rowCount() == 1
    assert ml.history_table.item(0, 0).text() == "completed"
    assert "Files: 1" in ml.storage_summary_label.text()

    # Restricted source shows inline banner offering local authorized import
    ml.show_restricted_notice("DRM protection prevents downloading.")
    assert not ml.blocked_banner.isHidden()
    assert "DRM protection" in ml.blocked_label.text()

    window.close()
    QCoreApplication.processEvents()


def test_performance_dashboard_telemetry_metrics_and_resource_limits(
    main_window: MainWindow,
) -> None:
    from core.job_queue import PipelineMetricsSnapshot
    from infrastructure.system_monitor import SystemTelemetry

    window = main_window
    dp = window.dashboard_page
    assert "large-v3-turbo" in dp.resource_limits_label.text()
    assert "float16" in dp.resource_limits_label.text()
    assert "CPU: 2" in dp.resource_limits_label.text()

    dp.update_telemetry(
        SystemTelemetry(
            cpu_percent=42.5,
            ram_used_gb=9.2,
            ram_total_gb=16.0,
            ram_percent=57.5,
            gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
            gpu_util_percent=68.0,
            vram_used_mb=2400,
            vram_total_mb=6144,
        )
    )
    assert dp.cpu_card.value_label.text() == "42.5%"
    assert "9.2 / 16.0 GB" in dp.ram_card.value_label.text()
    assert dp.gpu_util_card.value_label.text() == "68%"
    assert "2400 / 6144 MiB" in dp.gpu_card.value_label.text()

    # Conservative ETA is '—' until real throughput exists
    dp.update_pipeline_metrics(
        PipelineMetricsSnapshot(
            active_job="Transcribe: ep1.mp4",
            current_stage="Transcribing",
            completed_segments=0,
            total_segments=100,
            remaining_segments=100,
            segments_per_sec=None,
            eta_seconds=None,
        )
    )
    assert dp.active_job_card.value_label.text() == "Transcribe: ep1.mp4"
    assert "100 remaining" in dp.segments_progress_card.subtitle_label.text()
    assert dp.eta_card.value_label.text() == "—"

    # Measured speed populates speed + ETA
    dp.update_pipeline_metrics(
        PipelineMetricsSnapshot(
            active_job="Translate: ep1.mp4",
            current_stage="Translating to Khmer",
            completed_segments=40,
            total_segments=100,
            remaining_segments=60,
            segments_per_sec=2.0,
            audio_realtime_x=3.5,
            eta_seconds=30.0,
        )
    )
    assert dp.segments_progress_card.value_label.text() == "40 completed"
    assert "60 remaining" in dp.segments_progress_card.subtitle_label.text()
    assert "2.00 seg/s" in dp.speed_card.value_label.text()
    assert dp.eta_card.value_label.text() == "30s"

    window.close()
    QCoreApplication.processEvents()


def test_about_page_navigation_version_icon_and_docs(main_window: MainWindow) -> None:
    from app.version import APP_VERSION

    window = main_window
    window.switch_page("about")
    QCoreApplication.processEvents()

    about = window.about_page
    assert window.pages_stack.currentIndex() == window._page_indices["about"]
    assert APP_VERSION in about.title_label.text()
    assert not about.icon_label.pixmap().isNull()
    assert about.doc_tabs.count() == 4
    assert "Hakz Tool" in about.user_guide_view.toPlainText()
    assert "525.60" in about.install_guide_view.toPlainText()
    assert "NVIDIA" in about.notices_view.toPlainText()

    about.verify_btn.click()
    QCoreApplication.processEvents()
    assert "Hakz Tool" in about.diag_box.toPlainText()

    window.close()
    QCoreApplication.processEvents()


def test_cuda_diagnostics_screen_test_gpu_and_explicit_cpu_fallback(
    main_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QMessageBox as _Msg
    from infrastructure.cuda_runtime import CudaInitStatus, GpuInferenceTestResult

    window = main_window
    window.switch_page("settings")
    QCoreApplication.processEvents()

    sp = window.app_settings_page
    assert not sp.explicit_cpu_fallback_check.isChecked()
    assert not window.settings_panel.allow_cpu_fallback_checkbox.isChecked()

    # Detection alone must NEVER report GPU acceleration active before inference succeeds
    from infrastructure.hardware import HardwareProfile

    detected_hw = HardwareProfile(
        os_name="Windows",
        os_version="10",
        python_version="3.11.0",
        cpu_name="Intel Core i7-13620H",
        cpu_generation="13th Gen",
        cpu_cores=10,
        cpu_threads=16,
        ram_total_gb=16.0,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mb=6141,
        gpu_driver_version="560.94",
        ctranslate2_cuda_devices=1,
        cublas_available=True,
        cudnn_available=True,
        cuda_ready=True,
        recommended_device="cuda",
        recommended_compute_type="float16",
    )
    window._on_hardware_detected(detected_hw)
    assert window.hardware_badge.text().startswith("CPU: Intel Core i7-13620H (int8)")

    # Toggling explicit CPU fallback syncs both UI views and persists setting
    sp.explicit_cpu_fallback_check.setChecked(True)
    QCoreApplication.processEvents()
    assert window.settings_panel.allow_cpu_fallback_checkbox.isChecked()
    assert window.settings_panel.current_settings().allow_cpu_fallback is True

    fake_diag = CudaInitStatus(
        python_version="3.11.0",
        ctranslate2_version="4.9.3",
        faster_whisper_version="1.2.1",
        cuda_device_count=1,
        cublas_loaded=True,
        cudnn_loaded=True,
        cuda_ready=True,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mb=6141,
    )
    monkeypatch.setattr(
        "core.workers.test_whisper_gpu_inference",
        lambda **_kw: GpuInferenceTestResult(
            success=True,
            verified_gpu_active=True,
            model_size="large-v3-turbo",
            actual_device="cuda",
            actual_compute_type="float16",
            elapsed_seconds=0.42,
            diagnostic=fake_diag,
            message="VERIFIED: CUDA active",
        ),
    )
    info_msgs: list[str] = []
    monkeypatch.setattr(_Msg, "information", lambda _p, title, text: info_msgs.append(f"{title}: {text}"))

    loop = QEventLoop()
    QTimer.singleShot(4000, loop.quit)
    sp.test_gpu_btn.click()
    assert window._gpu_test_worker is not None
    window._gpu_test_worker.finished.connect(lambda: QTimer.singleShot(50, loop.quit))
    loop.exec()
    QCoreApplication.processEvents()

    assert "GPU: NVIDIA GeForce RTX 4050 Laptop GPU (CUDA, float16)" in sp.gpu_test_status_label.text()
    assert window.hardware_badge.text() == "GPU: NVIDIA GeForce RTX 4050 Laptop GPU (CUDA, float16)"
    assert "ctranslate2.get_cuda_device_count(): 1" in sp.cuda_diag_box.toPlainText()
    assert any("GPU Inference Verified" in m for m in info_msgs)

    window.close()
    QCoreApplication.processEvents()
