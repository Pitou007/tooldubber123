"""Manual live-hardware/API benchmark harness for 5m, 15m, 30m, and 60m videos.

Run manually with real media & GEMINI_API_KEY when measuring actual RTX 4050 + API latency:
    python scripts/benchmark_suite.py --video path/to/video.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import load_app_config
from database.repository import ProjectRepository
from infrastructure.system_monitor import collect_system_telemetry
from services.long_video_pipeline import transcribe_video_resumable
from services.rendering import RenderJobConfig, render_final_mp4
from services.translation import ProviderConfig, TranslationCache, TranslationEngine, create_translation_provider
from services.tts import SegmentAudioManager, TTSAudioCache, TTSProviderConfig, create_tts_provider


def run_live_benchmark(video_path: str, whisper_model: str = "large-v3-turbo") -> dict:
    app_cfg = load_app_config()
    peak_ram = 0.0
    peak_vram = 0
    cpu_samples: list[float] = []
    gpu_samples: list[float] = []

    def _sample() -> None:
        nonlocal peak_ram, peak_vram
        t = collect_system_telemetry(app_cfg.storage_dir, app_cfg.logs_dir)
        peak_ram = max(peak_ram, t.ram_used_gb)
        peak_vram = max(peak_vram, t.vram_used_mb)
        if t.cpu_percent is not None:
            cpu_samples.append(t.cpu_percent)
        if t.gpu_util_percent is not None:
            gpu_samples.append(t.gpu_util_percent)

    with tempfile.TemporaryDirectory(prefix="hakz_bench_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = ProjectRepository(db_path=tmp / "bench.db", workspaces_root=tmp / "ws")
        proj = repo.create_project("Live Benchmark", source_type="video", source_path=video_path)

        t_start = time.perf_counter()
        _sample()
        t0 = time.perf_counter()
        tr = transcribe_video_resumable(
            video_path=video_path,
            workspace_dir=proj.workspace_dir,
            model_size=whisper_model,
            batch_size=app_cfg.performance.whisper_batch_size,
            repo=repo,
            project_id=proj.id,
        )
        t_transcribe = time.perf_counter() - t0
        _sample()

        t1 = time.perf_counter()
        tl_cfg = ProviderConfig(
            provider_id="gemini",
            model=app_cfg.gemini_model,
            api_key=app_cfg.gemini_api_key,
            concurrent_requests=app_cfg.performance.translation_concurrent_requests,
        )
        engine = TranslationEngine(
            config=tl_cfg,
            provider=create_translation_provider(tl_cfg),
            cache=TranslationCache(repo),
        )
        summary = engine.translate(tr.segments)
        tl = summary.result
        t_translate = time.perf_counter() - t1
        _sample()

        t2 = time.perf_counter()
        tts_cfg = TTSProviderConfig(
            provider_id="edge_tts",
            voice_id="km-KH-PisethNeural",
            concurrent_requests=app_cfg.performance.tts_concurrent_requests,
        )
        mgr = SegmentAudioManager(
            tts_cfg,
            provider=create_tts_provider(tts_cfg),
            cache=TTSAudioCache(repo),
        )
        tts = mgr.synthesize_segments(tl.segments, output_dir=str(tmp / "tts"))
        t_tts = time.perf_counter() - t2
        _sample()

        t3 = time.perf_counter()
        rnd = render_final_mp4(
            RenderJobConfig(
                video_path=video_path,
                segments=tts.segments,
                output_directory=str(tmp / "exports"),
                output_filename="bench_final.mp4",
                narration_mode="project_tts",
                subtitle_mode="burn_in",
                encoder="auto",
            ),
            repo=repo,
            project_id=proj.id,
        )
        t_render = time.perf_counter() - t3
        _sample()
        total_time = time.perf_counter() - t_start

        sync_delta = abs(rnd.duration_seconds - tr.duration_seconds)
        return {
            "video_path": video_path,
            "segments": len(tr.segments),
            "transcription_seconds": round(t_transcribe, 2),
            "translation_seconds": round(t_translate, 2),
            "tts_seconds": round(t_tts, 2),
            "rendering_seconds": round(t_render, 2),
            "total_seconds": round(total_time, 2),
            "peak_ram_gb": round(peak_ram, 2),
            "peak_vram_mb": peak_vram,
            "avg_cpu_percent": round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else None,
            "avg_gpu_percent": round(sum(gpu_samples) / len(gpu_samples), 1) if gpu_samples else None,
            "failed_requests": tl.failed_count + tts.error_count,
            "encoder_used": rnd.encoder_used,
            "sync_duration_delta_seconds": round(sync_delta, 3),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hakz Tool live pipeline benchmark")
    parser.add_argument("--video", required=True, help="Path to local test video")
    parser.add_argument("--model", default="large-v3-turbo", help="Whisper model size")
    args = parser.parse_args()
    print(json.dumps(run_live_benchmark(args.video, args.model), indent=2))
