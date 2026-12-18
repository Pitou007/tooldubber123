"""SegmentAudioManager: batch/single/retry TTS orchestration, duration control & previews."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from core.models import Segment, SegmentStatus
from core.tts import TTSBatchResult, fit_audio_to_segment
from services.tts.base import (
    TTSProvider,
    TTSProviderConfig,
    TTSRequest,
    UnsupportedKhmerVoiceError,
)
from services.tts.cache import TTSAudioCache, build_tts_cache_key
from services.tts.providers import create_tts_provider


class SegmentAudioManager:
    """Orchestrates Khmer TTS generation, caching, voice preview, retries & timing control."""

    def __init__(
        self,
        config: TTSProviderConfig,
        *,
        provider: TTSProvider | None = None,
        cache: TTSAudioCache | None = None,
    ) -> None:
        self._config = config
        self._owns_provider = provider is None
        self._provider = provider or create_tts_provider(config)
        self._cache = cache if cache is not None else TTSAudioCache()

    def close(self) -> None:
        if self._owns_provider:
            self._provider.close()

    def validate_provider_khmer(
        self, on_log: Callable[[str, str], None] | None = None
    ) -> None:
        """Confirm provider & selected voice genuinely support Khmer before running."""
        spec = self._provider.verify_khmer_support(self._config.voice_id)
        if self._config.pitch_hz != 0 and not (
            spec.supports_pitch and self._provider.capabilities.supports_pitch
        ):
            if on_log is not None:
                on_log(
                    "WARN",
                    (
                        f"Provider '{self._provider.capabilities.display_name}' / voice "
                        f"'{spec.voice_id}' does not support pitch adjustment; generating at default pitch."
                    ),
                )

    def synthesize_voice_preview(
        self,
        sample_text: str,
        output_wav_path: str | Path,
        *,
        on_log: Callable[[str, str], None] | None = None,
    ) -> str:
        """Generate a short Khmer voice preview clip using active voice, speed, pitch & volume."""
        clean_text = (sample_text or "").strip()
        if not clean_text:
            raise ValueError("Enter a short Khmer sample phrase to preview.")

        self.validate_provider_khmer(on_log=on_log)
        out_path = Path(output_wav_path)
        out_dir = out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        req = TTSRequest(
            text=clean_text,
            voice_id=self._config.voice_id,
            speed_rate=self._config.speed_rate,
            volume_percent=self._config.volume_percent,
            pitch_hz=self._config.pitch_hz,
        )
        raw = self._provider.synthesize(req, out_dir, "voice_preview")
        ffmpeg_speed = (
            None
            if raw.applied_speed_natively
            else max(self._config.min_fit_speed, min(self._config.max_fit_speed, self._config.speed_rate))
        )
        fit_audio_to_segment(
            raw.file_path,
            str(out_path),
            segment_duration=60.0,
            max_speed=self._config.max_fit_speed,
            sample_rate=self._config.sample_rate,
            channels=self._config.channels,
            volume_percent=100 if raw.applied_volume_natively else self._config.volume_percent,
            manual_speed=ffmpeg_speed if ffmpeg_speed is not None else 1.0,
            min_speed=self._config.min_fit_speed,
        )
        return str(out_path)

    def retime_segment_audio(
        self,
        segment: Segment,
        output_dir: str | Path,
        *,
        manual_speed: float | None = None,
        volume_percent: int | None = None,
    ) -> Segment:
        """Adjust segment timing/speed/volume using existing raw (or fitted) audio without calling API."""
        out_dir = Path(output_dir)
        stem = f"seg_{segment.index:04d}"
        raw_candidates = [
            out_dir / f"{stem}_raw.wav",
            out_dir / f"{stem}_raw.mp3",
            Path(segment.audio_path) if segment.audio_path else Path(""),
        ]
        source_file = next(
            (p for p in raw_candidates if str(p) and p.is_file() and p.stat().st_size > 0),
            None,
        )
        if source_file is None:
            raise RuntimeError(
                f"No generated audio found for segment #{segment.index}. Generate its voice first."
            )

        fitted_wav = out_dir / f"{stem}_fitted.wav"
        target_file = fitted_wav
        if source_file.resolve() == fitted_wav.resolve():
            # Avoid in-place overwrite conflict by copying source before FFmpeg pass
            backup = out_dir / f"{stem}_retime_src.wav"
            backup.write_bytes(source_file.read_bytes())
            source_file = backup

        seg_dur = max(0.2, segment.end_seconds - segment.start_seconds)
        raw_dur, fitted_dur, speed_used, status = fit_audio_to_segment(
            str(source_file),
            str(target_file),
            segment_duration=seg_dur,
            max_speed=self._config.max_fit_speed,
            sample_rate=self._config.sample_rate,
            channels=self._config.channels,
            volume_percent=volume_percent if volume_percent is not None else self._config.volume_percent,
            manual_speed=manual_speed,
            min_speed=self._config.min_fit_speed,
        )
        return replace(
            segment,
            audio_path=str(target_file),
            raw_audio_duration=raw_dur if segment.raw_audio_duration <= 0 else segment.raw_audio_duration,
            fitted_audio_duration=fitted_dur,
            speed_factor=speed_used,
            status=status,
        )

    def synthesize_segments(
        self,
        segments: list[Segment],
        output_dir: str | Path,
        *,
        mode: str = "all",
        selected_indices: set[int] | None = None,
        manual_speeds: dict[int, float] | None = None,
        on_segment_updated: Callable[[Segment], None] | None = None,
        on_progress: Callable[[int, str], None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> TTSBatchResult:
        """Generate/fit Khmer audio for all, selected, failed-only, or resumed segments.

        Modes:
            - ``"all"``: synthesize all segments (reusing TTS cache when enabled).
            - ``"resume"``: skip segments whose existing audio file on disk is already valid & non-ERROR.
            - ``"selected"``: regenerate ONLY segments whose `index` is in `selected_indices`.
            - ``"failed_only"``: retry ONLY segments with `status == SegmentStatus.ERROR`.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not segments:
            return TTSBatchResult([], 0, 0, 0, str(out_dir), [])

        try:
            self.validate_provider_khmer(on_log=on_log)
        except UnsupportedKhmerVoiceError as exc:
            if on_log is not None:
                on_log("ERROR", str(exc))
            raise

        target_set = set(selected_indices or ())
        to_process: list[Segment] = []
        skipped_existing: dict[int, Segment] = {}

        for seg in segments:
            has_valid_clip = bool(
                seg.audio_path
                and Path(seg.audio_path).is_file()
                and Path(seg.audio_path).stat().st_size > 0
            )
            if mode == "selected" and seg.index not in target_set:
                skipped_existing[seg.index] = seg
            elif mode == "failed_only" and seg.status != SegmentStatus.ERROR:
                skipped_existing[seg.index] = seg
            elif mode == "resume" and has_valid_clip and seg.status in (SegmentStatus.OK, SegmentStatus.OVERFLOW):
                skipped_existing[seg.index] = seg
            else:
                to_process.append(seg)

        if not to_process:
            ok_n = sum(1 for s in segments if s.status == SegmentStatus.OK)
            ov_n = sum(1 for s in segments if s.status == SegmentStatus.OVERFLOW)
            err_n = sum(1 for s in segments if s.status == SegmentStatus.ERROR)
            if on_progress is not None:
                on_progress(100, "All target segments already have audio clips.")
            return TTSBatchResult(list(segments), ok_n, ov_n, err_n, str(out_dir), [])

        caps = self._provider.capabilities
        workers = max(
            1,
            min(
                self._config.max_workers,
                self._config.concurrent_requests,
                caps.max_workers,
                caps.max_concurrent_requests,
                len(to_process),
            ),
        )
        batch_size = max(1, self._config.batch_size)
        batches = [
            to_process[i : i + batch_size] for i in range(0, len(to_process), batch_size)
        ]

        if on_log is not None:
            on_log(
                "INFO",
                (
                    f"Starting Khmer TTS via '{caps.display_name}' (voice={self._config.voice_id}, "
                    f"mode={mode}, {len(to_process)} segment(s), workers={workers}, "
                    f"{self._config.sample_rate}Hz mono WAV, cache={'on' if self._config.cache_enabled else 'off'})."
                ),
            )

        cb_lock = threading.Lock()
        stats_lock = threading.Lock()
        results_by_index: dict[int, Segment] = dict(skipped_existing)
        errors: list[str] = []
        cache_hits = 0
        completed = 0
        total_targets = len(to_process)

        def _emit_log(lvl: str, msg: str) -> None:
            if on_log is not None:
                with cb_lock:
                    on_log(lvl, msg)

        def _emit_seg(seg: Segment) -> None:
            if on_segment_updated is not None:
                with cb_lock:
                    on_segment_updated(seg)

        def _process_one(seg: Segment) -> Segment:
            nonlocal cache_hits
            if is_cancelled is not None and is_cancelled():
                return seg

            khmer_text = seg.khmer_text.strip()
            if not khmer_text:
                err_msg = f"Segment #{seg.index} has empty Khmer text."
                _emit_log("ERROR", err_msg)
                with stats_lock:
                    errors.append(err_msg)
                err_seg = replace(
                    seg,
                    audio_path="",
                    raw_audio_duration=0.0,
                    fitted_audio_duration=0.0,
                    speed_factor=1.0,
                    status=SegmentStatus.ERROR,
                )
                _emit_seg(err_seg)
                return err_seg

            stem = f"seg_{seg.index:04d}"
            fitted_wav = out_dir / f"{stem}_fitted.wav"
            seg_dur = max(0.2, seg.end_seconds - seg.start_seconds)
            manual_spd = (manual_speeds or {}).get(seg.index)
            effective_speed_base = manual_spd if manual_spd is not None else self._config.speed_rate

            cache_key = build_tts_cache_key(
                provider_id=caps.provider_id,
                voice_id=self._config.voice_id,
                khmer_text=khmer_text,
                speed_rate=effective_speed_base,
                volume_percent=self._config.volume_percent,
                pitch_hz=self._config.pitch_hz,
                target_duration=seg_dur,
                max_fit_speed=self._config.max_fit_speed,
                sample_rate=self._config.sample_rate,
                channels=self._config.channels,
            )

            # Force fresh synthesis when regenerating selected segments explicitly unless desired
            if self._config.cache_enabled and mode != "selected":
                hit = self._cache.try_materialize(
                    cache_key=cache_key,
                    target_wav_path=fitted_wav,
                )
                if hit is not None:
                    with stats_lock:
                        cache_hits += 1
                    cached_status = (
                        SegmentStatus.OVERFLOW
                        if hit["status"] == SegmentStatus.OVERFLOW.value
                        else SegmentStatus.OK
                    )
                    done_seg = replace(
                        seg,
                        audio_path=hit["audio_path"],
                        raw_audio_duration=float(hit["raw_duration"]),
                        fitted_audio_duration=float(hit["fitted_duration"]),
                        speed_factor=float(hit["speed_factor"]),
                        status=cached_status,
                    )
                    _emit_seg(done_seg)
                    return done_seg

            try:
                req = TTSRequest(
                    text=khmer_text,
                    voice_id=self._config.voice_id,
                    speed_rate=self._config.speed_rate,
                    volume_percent=self._config.volume_percent,
                    pitch_hz=self._config.pitch_hz,
                )
                raw = self._provider.synthesize(req, out_dir, stem)

                # If user specified manual speed or non-1.0 base speed without native rate support:
                desired_manual = manual_spd
                if desired_manual is None and not raw.applied_speed_natively and abs(self._config.speed_rate - 1.0) > 0.01:
                    desired_manual = self._config.speed_rate

                raw_dur, fitted_dur, speed_used, status = fit_audio_to_segment(
                    raw.file_path,
                    str(fitted_wav),
                    segment_duration=seg_dur,
                    max_speed=self._config.max_fit_speed,
                    sample_rate=self._config.sample_rate,
                    channels=self._config.channels,
                    volume_percent=100 if raw.applied_volume_natively else self._config.volume_percent,
                    manual_speed=desired_manual,
                    min_speed=self._config.min_fit_speed,
                )
                if self._config.cache_enabled:
                    self._cache.store(
                        cache_key=cache_key,
                        provider_id=caps.provider_id,
                        voice_id=self._config.voice_id,
                        khmer_text=khmer_text,
                        audio_path=str(fitted_wav),
                        raw_duration=raw_dur,
                        fitted_duration=fitted_dur,
                        speed_factor=speed_used,
                        status=status.value,
                    )

                done_seg = replace(
                    seg,
                    audio_path=str(fitted_wav),
                    raw_audio_duration=raw_dur,
                    fitted_audio_duration=fitted_dur,
                    speed_factor=speed_used,
                    status=status,
                )
                if status == SegmentStatus.OVERFLOW:
                    _emit_log(
                        "WARN",
                        (
                            f"Segment #{seg.index} overflow: actual {fitted_dur:.2f}s > "
                            f"dialogue {seg_dur:.2f}s (speed {speed_used:.2f}x from {raw_dur:.2f}s)."
                        ),
                    )
                _emit_seg(done_seg)
                return done_seg
            except Exception as exc:
                err_msg = f"Segment #{seg.index} TTS failed: {exc}"
                _emit_log("ERROR", err_msg)
                with stats_lock:
                    errors.append(err_msg)
                err_seg = replace(
                    seg,
                    audio_path="",
                    raw_audio_duration=0.0,
                    fitted_audio_duration=0.0,
                    speed_factor=1.0,
                    status=SegmentStatus.ERROR,
                )
                _emit_seg(err_seg)
                return err_seg

        for batch_num, batch in enumerate(batches, start=1):
            if is_cancelled is not None and is_cancelled():
                break
            if on_log is not None and len(batches) > 1:
                _emit_log(
                    "INFO",
                    f"Processing TTS batch {batch_num}/{len(batches)} ({len(batch)} segment(s))...",
                )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures: dict[Future[Segment], Segment] = {
                    pool.submit(_process_one, seg): seg for seg in batch
                }
                for fut in as_completed(futures):
                    orig = futures[fut]
                    res_seg = fut.result()
                    results_by_index[orig.index] = res_seg
                    completed += 1
                    if on_progress is not None:
                        pct = int((completed / total_targets) * 100)
                        with cb_lock:
                            on_progress(
                                pct,
                                f"Synthesized {completed}/{total_targets} segment(s)",
                            )

        ordered = [results_by_index.get(seg.index, seg) for seg in segments]
        ok_count = sum(1 for s in ordered if s.status == SegmentStatus.OK)
        overflow_count = sum(1 for s in ordered if s.status == SegmentStatus.OVERFLOW)
        error_count = sum(1 for s in ordered if s.status == SegmentStatus.ERROR)

        if on_log is not None:
            _emit_log(
                "INFO",
                (
                    f"Khmer TTS summary: {ok_count} OK, {overflow_count} overflow, "
                    f"{error_count} error, {cache_hits} cache hit(s)."
                ),
            )

        return TTSBatchResult(
            segments=ordered,
            ok_count=ok_count,
            overflow_count=overflow_count,
            error_count=error_count,
            output_dir=str(out_dir),
            errors=errors,
        )
