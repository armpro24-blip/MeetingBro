from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

if __name__ == "__main__" and os.environ.get("MEETINGBRO_DESKTOP_TOKEN"):
    # Overlap cold imports with FastAPI setup. Lifespan still waits for
    # the resampler, Whisper load and Silero warm-up before declaring ready.
    from concurrent.futures import ThreadPoolExecutor
    from importlib import import_module

    _imports = ThreadPoolExecutor(max_workers=2)
    _imports.submit(import_module, "scipy.signal")
    _imports.submit(import_module, "silero_vad")
    _imports.shutdown(wait=False)

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from .desktop_guard import install_desktop_guard
from pydantic import BaseModel

from .asr.base import ASRAdapter
from .asr.faster_whisper_adapter import FasterWhisperAdapter
from .audio import AudioSource, MicrophoneSource, MixedAudioSource, SystemAudioLoopbackSource, WavFileSource
from .audio.devices import enumerate_audio_devices
from .exporter import export_meeting
from .hardware import HardwareProfile, detect_hardware_profile
from .llm.ollama import OllamaClient, installed_models
from .llm.openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig, _load_dotenv_if_present
from .schemas import (
    CreateNoteRequest,
    ErrorPayload,
    ExportMeetingRequest,
    ExportMeetingResponse,
    LanguageCode,
    MeetingListItem,
    Note,
    SessionStatePayload,
    SummarySnapshot,
)
from .session.manager import SessionConfig, SessionManager
from .session.profiles import DEFAULT_RUNTIME_PROFILE, normalize_runtime_profile, runtime_profile_defaults
from .storage.db import FinalNoteRevision, HistorySegment, Storage
from .summarization.heuristic import HeuristicSummarizer
from .summarization.llm import LLMSummarizer
from .translation.llm import LLMTranslator

logger = logging.getLogger("meetingbro")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "meetingbro.db"
DEFAULT_EXPORT_ROOT = PROJECT_ROOT / "exports"
DEFAULT_DIARIZATION_MODEL = (
    PROJECT_ROOT / "models" / "speaker-embedding" / "3dspeaker_campplus_sv_zh-cn_16k-common.onnx"
)
DEFAULT_PREVIEW_QWEN_DIR = PROJECT_ROOT / "models" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"


def _resolve_qwen_model_dir() -> Path:
    """Resolve the Qwen3 preview model dir (env override or the bundled default)."""
    env = os.environ.get("MEETINGBRO_PREVIEW_QWEN3_MODEL_DIR", "").strip()
    if not env:
        return DEFAULT_PREVIEW_QWEN_DIR
    path = Path(env)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _recommended_asr_executor_workers() -> int:
    # SessionManager drives at most one ASR call at a time per session, so more
    # than one ASR worker per session adds thread overhead without throughput gain.
    return 1


def _recommended_preview_asr_executor_workers() -> int:
    return 1


def _build_diarizer(hardware: HardwareProfile | None):
    """Build the speaker diarizer, or None when disabled (the default).

    Speaker diarization is opt-in (MEETINGBRO_DIARIZATION_ENABLED). The neural
    backend uses a sherpa-onnx speaker-embedding model for reliable cross-window
    identity; if the model is missing or fails to load it falls back to the
    dependency-free energy heuristic so a session never breaks over diarization.
    """
    if not _env_bool("MEETINGBRO_DIARIZATION_ENABLED", False):
        return None

    backend = os.environ.get("MEETINGBRO_DIARIZATION_BACKEND", "neural").strip().lower()
    if backend == "neural":
        model = os.environ.get("MEETINGBRO_DIARIZATION_MODEL", "").strip() or str(DEFAULT_DIARIZATION_MODEL)
        if Path(model).exists():
            try:
                from .diarization.neural import NeuralDiarizer

                diarizer = NeuralDiarizer(
                    model_path=model,
                    threshold=_env_float("MEETINGBRO_DIARIZATION_THRESHOLD", 0.5),
                    num_threads=_env_int("MEETINGBRO_DIARIZATION_NUM_THREADS", 1),
                    provider=_env_str_auto("MEETINGBRO_DIARIZATION_PROVIDER", "cpu"),
                )
                diarizer.ensure_loaded()
                logger.info("speaker diarization enabled (neural, model=%s)", Path(model).name)
                return diarizer
            except Exception as exc:
                logger.warning("neural diarizer load failed (%s); falling back to energy", exc)
        else:
            logger.warning(
                "diarization model not found at %s; falling back to energy diarizer", model
            )

    from .diarization.energy import EnergyDiarizer

    logger.info("speaker diarization enabled (energy heuristic)")
    return EnergyDiarizer()


def _recommended_summary_executor_workers() -> int:
    cores = os.cpu_count() or 4
    if cores >= 12:
        return 2
    return 1


def _recommended_translation_executor_workers() -> int:
    return 2


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning("invalid %s=%r, using default %.3f", name, value, default)
        return default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning("invalid %s=%r, using default %d", name, value, default)
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    logger.warning("invalid %s=%r, using default %s", name, value, default)
    return default


def _env_str_auto(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip()
    if not normalized or normalized.lower() == "auto":
        return default
    return normalized


def _profile_value(profile: dict[str, object], key: str, env_name: str, default: object) -> object:
    if env_name in os.environ:
        return os.environ[env_name]
    return profile.get(key, default)


def _profile_float(profile: dict[str, object], key: str, env_name: str, default: float) -> float:
    value = _profile_value(profile, key, env_name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning("invalid %s/%s=%r, using default %.3f", key, env_name, value, default)
        return default


def _profile_bool(profile: dict[str, object], key: str, env_name: str, default: bool) -> bool:
    value = _profile_value(profile, key, env_name, default)
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    logger.warning("invalid %s/%s=%r, using default %s", key, env_name, value, default)
    return default


def _runtime_settings_from_profile(profile_name: str) -> dict[str, object]:
    profile = runtime_profile_defaults(profile_name)
    return {
        "asr_accumulation_seconds": _profile_float(profile, "asr_accumulation_seconds", "MEETINGBRO_ASR_ACCUM_SECONDS", 1.5),
        "asr_early_flush_enabled": _profile_bool(profile, "asr_early_flush_enabled", "MEETINGBRO_ASR_EARLY_FLUSH_ENABLED", True),
        "asr_early_flush_min_seconds": _profile_float(profile, "asr_early_flush_min_seconds", "MEETINGBRO_ASR_EARLY_FLUSH_MIN_SECONDS", 0.8),
        "silence_commit_min_confidence": _profile_float(profile, "silence_commit_min_confidence", "MEETINGBRO_SILENCE_COMMIT_MIN_CONFIDENCE", 0.75),
        "silence_commit_min_duration_seconds": _profile_float(profile, "silence_commit_min_duration_seconds", "MEETINGBRO_SILENCE_COMMIT_MIN_DURATION_SECONDS", 0.6),
        "pre_vad_enabled": _profile_bool(profile, "pre_vad_enabled", "MEETINGBRO_PRE_VAD_ENABLED", True),
        "pre_vad_trailing_silence_seconds": _profile_float(profile, "pre_vad_trailing_silence_seconds", "MEETINGBRO_PRE_VAD_TRAILING_SILENCE_SECONDS", 0.45),
        "pre_vad_adaptive_trailing_silence_enabled": _profile_bool(profile, "pre_vad_adaptive_trailing_silence_enabled", "MEETINGBRO_PRE_VAD_ADAPTIVE_TRAILING_SILENCE_ENABLED", True),
        "pre_vad_adaptive_fast_trailing_silence_seconds": _profile_float(profile, "pre_vad_adaptive_fast_trailing_silence_seconds", "MEETINGBRO_PRE_VAD_ADAPTIVE_FAST_TRAILING_SILENCE_SECONDS", 0.30),
        "language_lock_enabled": _profile_bool(profile, "language_lock_enabled", "MEETINGBRO_LANGUAGE_LOCK_ENABLED", False),
        "weak_speech_rescue_enabled": _profile_bool(profile, "weak_speech_rescue_enabled", "MEETINGBRO_WEAK_SPEECH_RESCUE_ENABLED", True),
        "weak_speech_rescue_fast_window_seconds": _profile_float(profile, "weak_speech_rescue_fast_window_seconds", "MEETINGBRO_WEAK_SPEECH_RESCUE_FAST_WINDOW_SECONDS", 2.5),
        "resource_governor_policy": str(_profile_value(profile, "resource_governor_policy", "MEETINGBRO_RESOURCE_GOVERNOR_POLICY", "balanced")),
        "resource_pressure_rtf_threshold": _profile_float(profile, "resource_pressure_rtf_threshold", "MEETINGBRO_RESOURCE_PRESSURE_RTF_THRESHOLD", 0.9),
        "resource_critical_rtf_threshold": _profile_float(profile, "resource_critical_rtf_threshold", "MEETINGBRO_RESOURCE_CRITICAL_RTF_THRESHOLD", 1.25),
        "resource_pressure_backlog_seconds": _profile_float(profile, "resource_pressure_backlog_seconds", "MEETINGBRO_RESOURCE_PRESSURE_BACKLOG_SECONDS", 3.0),
        "resource_critical_backlog_seconds": _profile_float(profile, "resource_critical_backlog_seconds", "MEETINGBRO_RESOURCE_CRITICAL_BACKLOG_SECONDS", 6.0),
        "rolling_window_seconds": _profile_float(profile, "rolling_window_seconds", "MEETINGBRO_ROLLING_WINDOW_SECONDS", 180.0),
        "summary_tail_seconds": _profile_float(profile, "summary_tail_seconds", "MEETINGBRO_SUMMARY_TAIL_SECONDS", 120.0),
        "rolling_interval_seconds": _profile_float(profile, "rolling_interval_seconds", "MEETINGBRO_ROLLING_INTERVAL_SECONDS", 60.0),
        "memory_interval_seconds": _profile_float(profile, "memory_interval_seconds", "MEETINGBRO_MEMORY_INTERVAL_SECONDS", 120.0),
        "cumulative_interval_seconds": _profile_float(profile, "cumulative_interval_seconds", "MEETINGBRO_CUMULATIVE_INTERVAL_SECONDS", 180.0),
        "refinement_interval_seconds": _profile_float(profile, "refinement_interval_seconds", "MEETINGBRO_REFINEMENT_INTERVAL_SECONDS", 180.0),
        "min_segments_for_rolling": int(_profile_value(profile, "min_segments_for_rolling", "MEETINGBRO_MIN_SEGMENTS_FOR_ROLLING", 1)),
        "min_segments_for_memory": int(_profile_value(profile, "min_segments_for_memory", "MEETINGBRO_MIN_SEGMENTS_FOR_MEMORY", 3)),
        "min_segments_for_cumulative": int(_profile_value(profile, "min_segments_for_cumulative", "MEETINGBRO_MIN_SEGMENTS_FOR_CUMULATIVE", 3)),
        "min_segments_for_refinement": int(_profile_value(profile, "min_segments_for_refinement", "MEETINGBRO_MIN_SEGMENTS_FOR_REFINEMENT", 2)),
        "live_translation_backfill_limit": int(_profile_value(profile, "live_translation_backfill_limit", "MEETINGBRO_LIVE_TRANSLATION_BACKFILL_LIMIT", 20)),
        "live_translation_max_pending": int(_profile_value(profile, "live_translation_max_pending", "MEETINGBRO_LIVE_TRANSLATION_MAX_PENDING", 12)),
        "live_translation_safeguard_max_pending": int(_profile_value(profile, "live_translation_safeguard_max_pending", "MEETINGBRO_LIVE_TRANSLATION_SAFEGUARD_MAX_PENDING", 4)),
        "fast_preview_enabled": _profile_bool(profile, "fast_preview_enabled", "MEETINGBRO_FAST_PREVIEW_ENABLED", True),
    }


def _chunk_seconds_for_profile(profile_name: str) -> float:
    profile = runtime_profile_defaults(profile_name)
    return _profile_float(profile, "chunk_seconds", "MEETINGBRO_CHUNK_SECONDS", 0.5)


def _language_lock_enabled_for_speech(forced_language: Optional[str]) -> bool:
    return forced_language in {"zh", "en", "de"}


def _resolve_preview_runtime(
    *,
    profile_settings: dict[str, object],
    preview_asr: Optional[ASRAdapter],
    preview_backend_name: str,
    preview_device: Optional[str],
    formal_device: str,
) -> tuple[Optional[ASRAdapter], str, Optional[str]]:
    if bool(profile_settings.get("fast_preview_enabled", True)):
        return preview_asr, preview_backend_name, preview_device
    return None, "shared", formal_device


def _configured_preview_runtime(
    hardware: HardwareProfile | None,
    *,
    formal_device: str,
) -> tuple[str, str]:
    preview_backend = os.environ.get("MEETINGBRO_PREVIEW_ASR_BACKEND", "").strip().lower()
    if preview_backend == "shared":
        return "shared", formal_device
    if preview_backend == "qwen3":
        # Guard: the Qwen model is optional (987 MB, opt-in download). If it
        # is missing, degrade to a shared (formal-model) preview instead of
        # failing every preview decode — so enabling preview by default is safe.
        model_dir = _resolve_qwen_model_dir()
        try:
            available = model_dir.is_dir()
        except OSError:
            available = False
        if not available:
            logger.warning(
                "Qwen3 preview backend selected but model dir not found (%s); "
                "using shared preview instead",
                model_dir,
            )
            return "shared", formal_device
        return (
            "qwen3",
            _env_str_auto(
                "MEETINGBRO_PREVIEW_QWEN3_PROVIDER",
                hardware.recommended_qwen_provider if hardware is not None else "cpu",
            ),
        )

    if preview_backend == "whisper-streaming":
        return "whisper-streaming", formal_device

    # Auto-default: when no backend is explicitly set (or set to "auto"), prefer
    # whisper-streaming if the Qwen model dir does not exist (Whisper-only majority).
    # When the Qwen model dir exists, keep qwen3 as the default for performance users.
    preview_size = os.environ.get("MEETINGBRO_PREVIEW_WHISPER_SIZE", "").strip()
    if preview_backend in ("", "auto") and not preview_size:
        model_dir = _resolve_qwen_model_dir()
        if not model_dir.exists():
            logger.info(
                "auto preview backend: Qwen model dir not found (%s); defaulting to whisper-streaming",
                model_dir,
            )
            return "whisper-streaming", formal_device
        # Qwen model exists — keep qwen3 as default
        return (
            "qwen3",
            _env_str_auto(
                "MEETINGBRO_PREVIEW_QWEN3_PROVIDER",
                hardware.recommended_qwen_provider if hardware is not None else "cpu",
            ),
        )

    if not preview_size or preview_size.lower() == "shared":
        return "shared", formal_device

    preview_default_device = "cpu"
    if hardware is not None and hardware.recommended_whisper_device != "cuda":
        preview_default_device = hardware.recommended_whisper_device
    return (
        "faster_whisper",
        _env_str_auto("MEETINGBRO_PREVIEW_WHISPER_DEVICE", preview_default_device),
    )


def _should_load_preview_asr(
    *,
    profile_settings: dict[str, object],
    preview_backend_name: str,
) -> bool:
    return bool(profile_settings.get("fast_preview_enabled", True)) and preview_backend_name != "shared"


def _enforce_performance_requires_qwen(
    profile_name: str,
    *,
    preview_backend_name: str,
) -> tuple[str, Optional[str]]:
    if profile_name == "performance" and preview_backend_name != "qwen3":
        return (
            "balanced",
            "performance mode requires Qwen preview backend; switched to Balanced",
        )
    return profile_name, None


def _use_shared_preview(app: FastAPI) -> None:
    app.state.preview_asr = None
    app.state.preview_asr_backend_name = "shared"
    app.state.preview_asr_device = app.state.formal_asr_device
    app.state.preview_asr_prewarm_future = None


def _load_preview_asr(app: FastAPI, *, profile_name: str) -> None:
    backend = app.state.preview_asr_backend_name
    try:
        preview = _build_preview_asr(app.state.hardware_profile, formal_asr=app.state.asr)
    except Exception as exc:
        if backend != "qwen3":
            raise
        logger.warning("Qwen3 preview unavailable (%s); using shared Whisper", exc)
        preview = None
    if preview is None:
        _use_shared_preview(app)
        return
    app.state.preview_asr = preview
    logger.info("loaded preview ASR runtime_profile=%s backend=%s", profile_name, backend)
    warm = getattr(preview, "prewarm", None)
    if backend != "qwen3" or warm is None or not _env_bool("MEETINGBRO_PREVIEW_QWEN3_PREWARM", True):
        return

    async def prewarm() -> None:
        try:
            await asyncio.to_thread(warm)
        except Exception as exc:
            logger.warning("Qwen3 prewarm failed (%s); using shared Whisper", exc)
            if app.state.preview_asr is preview:
                _use_shared_preview(app)
        else:
            logger.info("Qwen3 preview ASR prewarm completed")

    app.state.preview_asr_prewarm_future = asyncio.create_task(prewarm())


async def _ensure_preview_asr_loaded(app: FastAPI, *, profile_name: str) -> None:
    async with app.state.preview_asr_build_lock:
        if app.state.preview_asr_backend_name == "shared":
            return
        if app.state.preview_asr is None:
            _load_preview_asr(app, profile_name=profile_name)
        # Don't hand a session an untested adapter or let a disconnect cancel
        # the shared startup task. Formal readiness remains independent.
        if app.state.preview_asr_prewarm_future is not None:
            await asyncio.shield(app.state.preview_asr_prewarm_future)


def _build_streaming_preview_adapter(formal_asr: ASRAdapter) -> "ASRAdapter":
    """Build the whisper-streaming preview lane, sharing the formal model."""
    from .asr.streaming_whisper_adapter import StreamingWhisperAdapter

    return StreamingWhisperAdapter(formal_asr)


def _build_preview_asr(hardware: HardwareProfile | None = None, formal_asr: Optional[ASRAdapter] = None) -> ASRAdapter | None:
    backend = os.environ.get("MEETINGBRO_PREVIEW_ASR_BACKEND", "").strip().lower()

    if backend == "shared":
        return None

    if backend == "whisper-streaming":
        if formal_asr is None:
            logger.warning(
                "whisper-streaming preview backend requested but formal_asr not provided; "
                "using shared preview instead"
            )
            return None
        return _build_streaming_preview_adapter(formal_asr)

    if backend == "qwen3":
        # Lazy import so that a missing sherpa-onnx never affects normal startup.
        from .asr.qwen3_asr_adapter import Qwen3ASRAdapter

        # Resolve relative paths against the project root so the backend can
        # be started from any working directory (env override or bundled default).
        model_dir_path = _resolve_qwen_model_dir()
        return Qwen3ASRAdapter(
            model_dir=model_dir_path,
            num_threads=_env_int(
                "MEETINGBRO_PREVIEW_QWEN3_NUM_THREADS",
                hardware.recommended_qwen_threads if hardware is not None else 2,
            ),
            provider=_env_str_auto(
                "MEETINGBRO_PREVIEW_QWEN3_PROVIDER",
                hardware.recommended_qwen_provider if hardware is not None else "cpu",
            ),
            max_total_len=_env_int("MEETINGBRO_PREVIEW_QWEN3_MAX_TOTAL_LEN", 256),
            max_new_tokens=_env_int("MEETINGBRO_PREVIEW_QWEN3_MAX_NEW_TOKENS", 96),
            filter_language_script=_env_bool(
                "MEETINGBRO_PREVIEW_QWEN3_FILTER_LANGUAGE_SCRIPT", True
            ),
            suppress_fillers=_env_bool("MEETINGBRO_PREVIEW_QWEN3_SUPPRESS_FILLERS", True),
        )

    # Default: dedicated faster-whisper model, or None → fall back to shared model.
    model_size = os.environ.get("MEETINGBRO_PREVIEW_WHISPER_SIZE", "").strip()
    if not model_size or model_size.lower() == "shared":
        return None
    preview_default_device = "cpu"
    if hardware is not None and hardware.recommended_whisper_device != "cuda":
        preview_default_device = hardware.recommended_whisper_device
    preview_device = _env_str_auto("MEETINGBRO_PREVIEW_WHISPER_DEVICE", preview_default_device)
    preview_compute_default = "int8" if preview_device == "cpu" else (
        hardware.recommended_whisper_compute_type if hardware is not None else "float16"
    )

    return FasterWhisperAdapter(
        model_size=model_size,
        device=preview_device,
        compute_type=_env_str_auto("MEETINGBRO_PREVIEW_WHISPER_COMPUTE_TYPE", preview_compute_default),
        beam_size=_env_int("MEETINGBRO_PREVIEW_WHISPER_BEAM_SIZE", 1),
        cpu_threads=_env_int("MEETINGBRO_PREVIEW_WHISPER_CPU_THREADS", 0),
        num_workers=_env_int("MEETINGBRO_PREVIEW_WHISPER_NUM_WORKERS", 1),
        vad_threshold=_env_float(
            "MEETINGBRO_PREVIEW_WHISPER_VAD_THRESHOLD",
            _env_float("MEETINGBRO_WHISPER_VAD_THRESHOLD", 0.3),
        ),
        vad_min_speech_ms=_env_int(
            "MEETINGBRO_PREVIEW_WHISPER_VAD_MIN_SPEECH_MS",
            _env_int("MEETINGBRO_WHISPER_VAD_MIN_SPEECH_MS", 100),
        ),
        vad_min_silence_ms=_env_int(
            "MEETINGBRO_PREVIEW_WHISPER_VAD_MIN_SILENCE_MS",
            _env_int("MEETINGBRO_WHISPER_VAD_MIN_SILENCE_MS", 300),
        ),
        vad_speech_pad_ms=_env_int(
            "MEETINGBRO_PREVIEW_WHISPER_VAD_SPEECH_PAD_MS",
            _env_int("MEETINGBRO_WHISPER_VAD_SPEECH_PAD_MS", 400),
        ),
        multilingual=_env_bool("MEETINGBRO_PREVIEW_WHISPER_MULTILINGUAL", True),
        language_detection_threshold=_env_float(
            "MEETINGBRO_PREVIEW_WHISPER_LANGUAGE_DETECTION_THRESHOLD",
            0.5,
        ),
        language_detection_segments=_env_int(
            "MEETINGBRO_PREVIEW_WHISPER_LANGUAGE_DETECTION_SEGMENTS",
            1,
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("MEETINGBRO_DESKTOP_TOKEN"):
        import onnxruntime
        onnxruntime.disable_telemetry_events()
    _load_dotenv_if_present()
    hardware = detect_hardware_profile()
    startup_runtime_profile = normalize_runtime_profile(
        os.environ.get("MEETINGBRO_RUNTIME_PROFILE")
        or getattr(hardware, "recommended_runtime_profile", DEFAULT_RUNTIME_PROFILE)
    )
    startup_profile_settings = _runtime_settings_from_profile(startup_runtime_profile)
    storage = Storage(Path(os.environ.get("MEETINGBRO_DB", str(DEFAULT_DB_PATH))))
    whisper_size = _env_str_auto("MEETINGBRO_WHISPER_SIZE", hardware.recommended_whisper_size)
    whisper_device = _env_str_auto("MEETINGBRO_WHISPER_DEVICE", hardware.recommended_whisper_device)
    whisper_compute_type = _env_str_auto("MEETINGBRO_WHISPER_COMPUTE_TYPE", hardware.recommended_whisper_compute_type)
    asr = FasterWhisperAdapter(
        model_size=whisper_size,
        device=whisper_device,
        compute_type=whisper_compute_type,
        beam_size=_env_int("MEETINGBRO_WHISPER_BEAM_SIZE", 1),
        cpu_threads=_env_int("MEETINGBRO_WHISPER_CPU_THREADS", 0),
        num_workers=_env_int("MEETINGBRO_WHISPER_NUM_WORKERS", 1),
        vad_threshold=_env_float("MEETINGBRO_WHISPER_VAD_THRESHOLD", 0.3),
        vad_min_speech_ms=_env_int("MEETINGBRO_WHISPER_VAD_MIN_SPEECH_MS", 100),
        vad_min_silence_ms=_env_int("MEETINGBRO_WHISPER_VAD_MIN_SILENCE_MS", 300),
        vad_speech_pad_ms=_env_int("MEETINGBRO_WHISPER_VAD_SPEECH_PAD_MS", 400),
        multilingual=_env_bool("MEETINGBRO_WHISPER_MULTILINGUAL", False),
        language_detection_threshold=_env_float("MEETINGBRO_WHISPER_LANGUAGE_DETECTION_THRESHOLD", 0.5),
        language_detection_segments=_env_int("MEETINGBRO_WHISPER_LANGUAGE_DETECTION_SEGMENTS", 1),
    )
    _preview_asr_backend_name, _preview_asr_device = _configured_preview_runtime(
        hardware,
        formal_device=whisper_device,
    )
    app.state.storage = storage
    app.state.hardware_profile = hardware
    app.state.asr = asr
    app.state.formal_asr_device = whisper_device
    app.state.whisper_size = whisper_size
    app.state.whisper_compute_type = whisper_compute_type
    app.state.preview_asr = None
    app.state.preview_asr_prewarm_future = None
    app.state.preview_asr_backend_name = _preview_asr_backend_name
    app.state.preview_asr_device = _preview_asr_device
    app.state.preview_asr_build_lock = asyncio.Lock()
    # Speaker diarization is opt-in and shared across sessions (reset per session
    # in the WS handler); None when disabled.
    app.state.diarizer = _build_diarizer(hardware)
    # Readiness state surfaced via /health so the desktop app can show a
    # "preparing speech model" screen instead of a hung UI on first run (the
    # Whisper model downloads/loads lazily and can take minutes the first time).
    app.state.ready = False
    app.state.ready_phase = "loading_model"
    app.state.ready_detail = None
    if _should_load_preview_asr(
        profile_settings=startup_profile_settings,
        preview_backend_name=_preview_asr_backend_name,
    ):
        _load_preview_asr(app, profile_name=startup_runtime_profile)
    logger.info(
        "MeetingBro backend starting db=%s hardware=%s hardware_summary=%s whisper_size=%s whisper_device=%s compute=%s beam=%d cpu_threads=%d whisper_workers=%d preview_backend=%s preview_device=%s preview_compute=%s preview_asr_workers=%d preview_loaded=%s chunk=%.2fs accum=%.2fs silence_rms=%.4f audio_conditioning=%s denoise=%s pre_vad=%s pre_vad_conditioning=%s pre_vad_threshold=%.2f pre_vad_energy_rms=%.4f pre_vad_max=%.1fs weak_rescue=%s weak_rescue_rms=%.4f..%.4f language_lock=%s asr_retry=%s asr_safeguard=%s safeguard_rtf=%.2f suspicious_no_speech=%.2f suspicious_avg_logprob=%.2f suspicious_compression=%.2f mixed_mic_gain=%.2f mixed_system_gain=%.2f mixed_auto_balance=%s mixed_max_mic_boost=%.2f asr_workers=%d summary_workers=%d translation_workers=%d translation_backfill=%d translation_max_pending=%d",
        storage._db_path,
        hardware.label,
        hardware.summary,
        whisper_size,
        whisper_device,
        whisper_compute_type,
        _env_int("MEETINGBRO_WHISPER_BEAM_SIZE", 1),
        _env_int("MEETINGBRO_WHISPER_CPU_THREADS", 0),
        _env_int("MEETINGBRO_WHISPER_NUM_WORKERS", 1),
        app.state.preview_asr_backend_name,
        app.state.preview_asr_device,
        _env_str_auto("MEETINGBRO_PREVIEW_WHISPER_COMPUTE_TYPE", "int8"),
        _env_int(
            "MEETINGBRO_PREVIEW_ASR_EXECUTOR_WORKERS",
            _recommended_preview_asr_executor_workers(),
        ),
        app.state.preview_asr is not None,
        _env_float("MEETINGBRO_CHUNK_SECONDS", 0.5),
        _env_float("MEETINGBRO_ASR_ACCUM_SECONDS", 1.5),
        _env_float("MEETINGBRO_SILENCE_RMS_THRESHOLD", 0.002),
        _env_bool("MEETINGBRO_AUDIO_CONDITIONING_ENABLED", True),
        _env_bool("MEETINGBRO_DENOISE_ENABLED", False),
        _env_bool("MEETINGBRO_PRE_VAD_ENABLED", True),
        _env_bool("MEETINGBRO_PRE_VAD_CONDITIONING_ENABLED", True),
        _env_float("MEETINGBRO_PRE_VAD_THRESHOLD", 0.38),
        _env_float("MEETINGBRO_PRE_VAD_ENERGY_RMS_THRESHOLD", 0.005),
        _env_float("MEETINGBRO_PRE_VAD_MAX_SEGMENT_SECONDS", 8.0),
        _env_bool("MEETINGBRO_WEAK_SPEECH_RESCUE_ENABLED", True),
        _env_float("MEETINGBRO_WEAK_SPEECH_RESCUE_RMS_MIN", 0.0008),
        _env_float("MEETINGBRO_WEAK_SPEECH_RESCUE_RMS_MAX", 0.02),
        _env_bool("MEETINGBRO_LANGUAGE_LOCK_ENABLED", False),
        _env_bool("MEETINGBRO_ASR_RETRY_ENABLED", True),
        _env_bool("MEETINGBRO_ASR_SAFEGUARD_ENABLED", True),
        _env_float("MEETINGBRO_ASR_SAFEGUARD_RTF_THRESHOLD", 0.9),
        _env_float("MEETINGBRO_SUSPICIOUS_SEGMENT_NO_SPEECH_PROB", 0.6),
        _env_float("MEETINGBRO_SUSPICIOUS_SEGMENT_AVG_LOGPROB", -0.9),
        _env_float("MEETINGBRO_SUSPICIOUS_SEGMENT_COMPRESSION_RATIO", 2.1),
        _env_float("MEETINGBRO_MIXED_MIC_GAIN", 1.2),
        _env_float("MEETINGBRO_MIXED_SYSTEM_GAIN", 1.0),
        _env_bool("MEETINGBRO_MIXED_AUTO_BALANCE_ENABLED", True),
        _env_float("MEETINGBRO_MIXED_MAX_MIC_BOOST", 1.8),
        _env_int("MEETINGBRO_ASR_EXECUTOR_WORKERS", _recommended_asr_executor_workers()),
        _env_int("MEETINGBRO_SUMMARY_EXECUTOR_WORKERS", _recommended_summary_executor_workers()),
        _env_int("MEETINGBRO_TRANSLATION_EXECUTOR_WORKERS", _recommended_translation_executor_workers()),
        _env_int("MEETINGBRO_LIVE_TRANSLATION_BACKFILL_LIMIT", 20),
        _env_int("MEETINGBRO_LIVE_TRANSLATION_MAX_PENDING", 12),
    )
    async def _warm_up_formal_asr() -> None:
        loop = asyncio.get_running_loop()
        try:
            if os.environ.get("MEETINGBRO_DESKTOP_TOKEN"):
                # Import the resampler alongside Whisper, not on the capture loop.
                from importlib import import_module
                import numpy as np
                from .audio.vad import SileroSpeechDetector

                await asyncio.gather(
                    asyncio.to_thread(asr.ensure_loaded),
                    asyncio.to_thread(import_module, "scipy.signal"),
                    asyncio.to_thread(SileroSpeechDetector().detect, np.zeros(1600, dtype=np.float32), 16000),
                )
            else:
                await loop.run_in_executor(None, asr.ensure_loaded)
        except Exception as exc:  # noqa: BLE001 - surface any load/download failure
            app.state.ready_phase = "error"
            app.state.ready_detail = str(exc)
            logger.warning("formal ASR warm-up failed: %s", exc)
        else:
            app.state.ready = True
            app.state.ready_phase = "ready"
            app.state.ready_detail = None
            logger.info("formal ASR ready (model=%s device=%s)", whisper_size, whisper_device)

    warm_up_task = asyncio.create_task(_warm_up_formal_asr())
    try:
        yield
    finally:
        warm_up_task.cancel()
        try:
            await warm_up_task
        except (asyncio.CancelledError, Exception):
            pass
        storage.close()
        logger.info("MeetingBro backend stopping")


app = FastAPI(title="MeetingBro backend", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
install_desktop_guard(app)


@app.get("/health")
async def health() -> dict:
    # ``ready`` becomes true once the formal ASR model is materialized. ``phase``
    # is one of: loading_model | ready | error. The desktop supervisor keys its
    # startup gate off these fields (process-alive + ready), never a fixed timeout.
    return {
        "status": "ok",
        "version": "0.1.0",
        "ready": bool(getattr(app.state, "ready", False)),
        "phase": getattr(app.state, "ready_phase", "loading_model"),
        "detail": getattr(app.state, "ready_detail", None),
    }


def _mask_secret(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    tail = value[-4:] if len(value) >= 4 else value
    return f"••••{tail}"


@app.get("/audio/devices")
async def audio_devices() -> dict:
    # Read-only enumeration for the in-app device picker. Safe to call anytime.
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, enumerate_audio_devices)


@app.get("/config")
async def get_config() -> dict:
    # Effective startup config + hardware recommendations. Never returns the LLM
    # key value — only whether one is configured and a masked tail.
    hardware = getattr(app.state, "hardware_profile", None)
    llm_key = os.environ.get("MEETINGBRO_LLM_API_KEY") or os.environ.get("LONGCAT_API_KEY")
    mode = os.environ.get("MEETINGBRO_LLM_PROVIDER")
    remote = mode in (None, "compatible")
    if not remote:
        llm_key = None
    return {
        "whisper_size": getattr(app.state, "whisper_size", "auto"),
        "whisper_device": getattr(app.state, "formal_asr_device", "cpu"),
        "whisper_compute_type": getattr(app.state, "whisper_compute_type", "auto"),
        "preview_backend": app.state.preview_asr_backend_name if getattr(app.state, "preview_asr", None) else "shared",
        "port": _env_int("MEETINGBRO_PORT", 8765),
        "cuda_available": bool(getattr(hardware, "ctranslate2_cuda_available", False)),
        "llm_provider": mode,
        "llm_configured": bool(llm_key or (mode == "ollama" and os.environ.get("MEETINGBRO_LLM_MODEL"))),
        "llm_key_masked": _mask_secret(llm_key),
        "llm_model": os.environ.get("MEETINGBRO_LLM_MODEL") if remote or mode == "ollama" else None,
        "llm_base_url": os.environ.get("MEETINGBRO_LLM_BASE_URL") if remote else None,
        "hardware": {
            "label": getattr(hardware, "label", "unknown"),
            "summary": getattr(hardware, "summary", None),
            "recommended_whisper_size": getattr(hardware, "recommended_whisper_size", "small"),
            "recommended_whisper_device": getattr(hardware, "recommended_whisper_device", "cpu"),
            "recommended_runtime_profile": getattr(hardware, "recommended_runtime_profile", DEFAULT_RUNTIME_PROFILE),
        },
    }


@app.get("/config/ollama-models")
def ollama_models() -> dict:
    """Discover installed models only when requested by the user."""
    try:
        return {"models": installed_models()}
    except RuntimeError as exc:
        return {"models": [], "error": str(exc)}


class TestLlmRequest(BaseModel):
    provider: str = "compatible"
    api_key: str = ""
    base_url: Optional[str] = None
    model: Optional[str] = None


@app.post("/config/test-llm")
async def test_llm(req: TestLlmRequest) -> dict:
    # Validate credentials with one tiny chat call. Does not touch global state
    # and never restarts the backend.
    if req.provider == "ollama":
        model = req.model or ""
        client = OllamaClient(model)
    elif req.provider == "compatible":
        api_key = req.api_key.strip()
        if not api_key:
            return {"ok": False, "error": "API key is required."}
        base_url = (req.base_url or "https://api.openai.com/v1").strip().rstrip("/")
        model = (req.model or "gpt-4o-mini").strip()
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(api_key=api_key, base_url=base_url, model=model, timeout_seconds=20.0)
        )
    else:
        return {"ok": False, "error": "Unknown provider."}

    loop = asyncio.get_running_loop()
    start = datetime.now(timezone.utc)
    try:
        await loop.run_in_executor(
            None,
            lambda: client.chat(system="You are a connectivity check.", user="Reply with OK.",
                                max_tokens=128 if req.provider == "ollama" else 5),
        )
    except Exception as exc:  # noqa: BLE001 - surface the provider error to the UI
        return {"ok": False, "model": model, "error": str(exc)}
    latency_ms = int((datetime.now(timezone.utc) - start).total_seconds() * 1000)
    return {"ok": True, "model": model, "latency_ms": latency_ms}


@app.post("/notes", response_model=Note)
async def create_note(req: CreateNoteRequest) -> Note:
    storage: Storage = app.state.storage
    note = Note(
        id=str(uuid.uuid4()),
        meeting_id=req.meeting_id,
        content=req.content,
        source_type=req.source_type,
        source_id=req.source_id,
        created_at=datetime.now(tz=timezone.utc),
    )
    storage.insert_note(note)
    return note


@app.get("/meetings", response_model=list[MeetingListItem])
async def list_meetings_endpoint(
    limit: int = Query(default=100, ge=1, le=500),
) -> list[MeetingListItem]:
    """List past meetings (newest first) for the history browser."""
    storage: Storage = app.state.storage
    items: list[MeetingListItem] = []
    for m in storage.list_meetings(limit=limit):
        first_text = str(m.get("first_text") or "").strip()
        title = first_text[:80] if first_text else None
        items.append(
            MeetingListItem(
                id=str(m["id"]),
                started_at=m["started_at"],  # type: ignore[arg-type]
                ended_at=m["ended_at"],  # type: ignore[arg-type]
                preferred_summary_language=str(m["preferred_summary_language"]),
                segment_count=int(m["segment_count"] or 0),
                title=title,
            )
        )
    return items


@app.delete("/meetings/{meeting_id}")
async def delete_meeting_endpoint(meeting_id: str) -> dict[str, bool]:
    """Delete a past meeting and all of its data (transcript, summaries, notes)."""
    storage: Storage = app.state.storage
    if storage.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    storage.delete_meeting(meeting_id)
    return {"deleted": True}


@app.get("/meetings/{meeting_id}/notes", response_model=list[Note])
async def list_notes(meeting_id: str) -> list[Note]:
    storage: Storage = app.state.storage
    return storage.list_notes(meeting_id)


class TranscriptCorrection(BaseModel):
    text: str | None


@app.patch("/meetings/{meeting_id}/transcript/{segment_id}")
async def correct_transcript(meeting_id: str, segment_id: str, req: TranscriptCorrection) -> HistorySegment:
    """Save corrected text, or restore the original with null. Never regenerate notes."""
    if req.text is not None and not req.text.strip():
        raise HTTPException(status_code=422, detail="correction cannot be blank")
    storage: Storage = app.state.storage
    try:
        return storage.correct_segment(meeting_id, segment_id, req.text)
    except KeyError:
        raise HTTPException(status_code=404, detail="transcript segment not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/meetings/{meeting_id}/transcript", response_model=list[HistorySegment])
async def list_transcript(meeting_id: str) -> list[HistorySegment]:
    storage: Storage = app.state.storage
    return storage.list_segments(meeting_id)


@app.get("/meetings/{meeting_id}/final-note-revisions")
def list_final_note_revisions(meeting_id: str) -> list[FinalNoteRevision]:
    """List offline revisions separately from the original summaries."""
    return app.state.storage.list_revisions(meeting_id)


@app.post("/meetings/{meeting_id}/final-note-revisions")
def refresh_final_notes(meeting_id: str) -> list[FinalNoteRevision]:
    """Generate notes locally from saved corrections, bypassing configured providers."""
    storage: Storage = app.state.storage
    meeting = storage.get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    if meeting["ended_at"] is None:
        raise HTTPException(status_code=409, detail="Meeting has not ended.")
    segments = storage.list_segments(meeting_id)
    if not any(s.original_text is not None for s in segments):
        raise HTTPException(status_code=409, detail="Save a transcript correction first.")
    language = meeting["preferred_summary_language"]
    content = HeuristicSummarizer().summarize(
        segments, kind="final_summary", language=language if language in ("de", "zh") else "en",
    )
    if not content:
        raise HTTPException(status_code=422, detail="No excerpts available for final notes.")
    try:
        storage.save_revision(meeting_id, segments, content)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return storage.list_revisions(meeting_id)


@app.get("/meetings/{meeting_id}/summaries", response_model=list[SummarySnapshot])
async def list_summaries(
    meeting_id: str,
    summary_type: Optional[str] = Query(default=None),
) -> list[SummarySnapshot]:
    storage: Storage = app.state.storage
    return storage.list_snapshots(meeting_id, summary_type=summary_type)  # type: ignore[arg-type]


@app.post("/meetings/{meeting_id}/export", response_model=ExportMeetingResponse)
async def export_meeting_endpoint(
    meeting_id: str,
    bilingual: bool = Query(False),
    target_language: Optional[LanguageCode] = Query(None),
    req: ExportMeetingRequest | None = None,
) -> ExportMeetingResponse:
    storage: Storage = app.state.storage
    req_data = req.model_dump(exclude_none=True) if req is not None else {}
    requested_export_root = req_data.pop("export_root", None)
    requested_export_dir = req_data.pop("export_dir", None)
    export_root = Path(requested_export_root or os.environ.get("MEETINGBRO_EXPORT_ROOT", str(DEFAULT_EXPORT_ROOT)))
    try:
        return export_meeting(
            storage,
            meeting_id=meeting_id,
            export_root=export_root,
            export_dir=Path(requested_export_dir) if requested_export_dir else None,
            client_metadata=req_data,
            bilingual=bilingual,
            target_language=target_language,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="meeting not found")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"export failed: {exc}")


def _normalize_mic_device(device: Optional[str]) -> "int | str | None":
    # sounddevice accepts an int index or a name string. The picker sends the
    # query_devices index as a string, so coerce numeric ids back to int.
    if device is None or device == "":
        return None
    return int(device) if str(device).isdigit() else device


def _build_audio_source(
    source: str,
    *,
    chunk_seconds: Optional[float] = None,
    mic_device: Optional[str] = None,
    speaker_name: Optional[str] = None,
) -> AudioSource:
    """Build an AudioSource from a URI-like spec.

    - "mic" or empty: microphone capture (offline / in-person mode).
    - "loopback" / "system": platform system-audio loopback (Windows WASAPI,
      macOS virtual loopback device, Linux PulseAudio/PipeWire monitor).
    - "mixed": microphone + system loopback mixed together.
    - "sample": replay the bundled demo clip (``data/sample_en.wav``) at natural
      pace so a first-time user / tester can see the full transcribe → summarize
      pipeline without configuring any audio device or meeting platform.
    - "file:<path>": replay a WAV file for the E2E vertical-slice test.

    ``mic_device`` / ``speaker_name`` optionally pin a specific input / output
    device chosen in the UI; when omitted the platform default is used.
    """
    chunk_seconds = chunk_seconds if chunk_seconds is not None else _env_float("MEETINGBRO_CHUNK_SECONDS", 0.5)
    mic = _normalize_mic_device(mic_device)
    speaker = speaker_name or None
    if not source or source == "mic":
        return MicrophoneSource(sample_rate=16_000, chunk_seconds=chunk_seconds, device=mic)
    if source in ("loopback", "system"):
        return SystemAudioLoopbackSource(sample_rate=16_000, chunk_seconds=chunk_seconds, speaker_name=speaker)
    if source == "mixed":
        return MixedAudioSource(
            sample_rate=16_000,
            chunk_seconds=chunk_seconds,
            microphone_gain=_env_float("MEETINGBRO_MIXED_MIC_GAIN", 1.2),
            system_gain=_env_float("MEETINGBRO_MIXED_SYSTEM_GAIN", 1.0),
            auto_balance_enabled=_env_bool("MEETINGBRO_MIXED_AUTO_BALANCE_ENABLED", True),
            max_microphone_boost=_env_float("MEETINGBRO_MIXED_MAX_MIC_BOOST", 1.8),
            microphone_activity_floor=_env_float("MEETINGBRO_MIXED_MIC_ACTIVITY_FLOOR", 0.008),
            balance_smoothing=_env_float("MEETINGBRO_MIXED_BALANCE_SMOOTHING", 0.35),
            microphone_device=mic,
            speaker_name=speaker,
        )
    if source == "sample":
        sample_path = PROJECT_ROOT / "data" / "sample_en.wav"
        if not sample_path.exists():
            raise FileNotFoundError(sample_path)
        # realtime=True replays at natural pace: a live-feeling demo that also
        # respects the bounded input queue (offline-fast replay would flood it).
        return WavFileSource(
            sample_path,
            sample_rate=16_000,
            chunk_seconds=_env_float("MEETINGBRO_SAMPLE_CHUNK_SECONDS", 0.5),
            realtime=True,
        )
    if source.startswith("file:"):
        path = Path(source[len("file:") :]).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return WavFileSource(
            path,
            sample_rate=16_000,
            chunk_seconds=_env_float("MEETINGBRO_FILE_CHUNK_SECONDS", 5.0),
            realtime=False,
        )
    raise ValueError(f"unsupported audio source: {source}")


async def _forward_events(manager: SessionManager, ws: WebSocket) -> None:
    async for ev in manager.events():
        await ws.send_text(json.dumps({"type": ev.type, "payload": ev.payload}))


@app.websocket("/ws/session")
async def session_ws(
    ws: WebSocket,
    source: str = Query(default="mic"),
    summary_language: str = Query(default="en"),
    forced_language: Optional[str] = Query(default=None),
    vocabulary_hint: Optional[str] = Query(default=None),
    runtime_profile: Optional[str] = Query(default=None),
    audio_device: Optional[str] = Query(default=None),
    loopback_device: Optional[str] = Query(default=None),
) -> None:
    await ws.accept()

    summary_lang: LanguageCode = summary_language if summary_language in ("zh", "en", "de") else "en"  # type: ignore[assignment]
    hardware_profile = getattr(app.state, "hardware_profile", None)
    default_runtime_profile = (
        hardware_profile.recommended_runtime_profile
        if hardware_profile is not None
        else DEFAULT_RUNTIME_PROFILE
    )
    profile_name = normalize_runtime_profile(
        runtime_profile or os.environ.get("MEETINGBRO_RUNTIME_PROFILE") or default_runtime_profile
    )
    profile_settings = _runtime_settings_from_profile(profile_name)
    profile_settings["language_lock_enabled"] = _language_lock_enabled_for_speech(forced_language)
    chunk_seconds = _chunk_seconds_for_profile(profile_name)
    if _should_load_preview_asr(
        profile_settings=profile_settings,
        preview_backend_name=getattr(app.state, "preview_asr_backend_name", "shared"),
    ):
        await _ensure_preview_asr_loaded(app, profile_name=profile_name)
    session_preview_asr, session_preview_backend_name, session_preview_device = _resolve_preview_runtime(
        profile_settings=profile_settings,
        preview_asr=app.state.preview_asr,
        preview_backend_name=app.state.preview_asr_backend_name,
        preview_device=getattr(app.state, "preview_asr_device", None),
        formal_device=getattr(app.state, "formal_asr_device", "cpu"),
    )
    profile_name, performance_warning = _enforce_performance_requires_qwen(
        profile_name,
        preview_backend_name=session_preview_backend_name,
    )
    if performance_warning is not None:
        profile_settings = _runtime_settings_from_profile(profile_name)
        profile_settings["language_lock_enabled"] = _language_lock_enabled_for_speech(forced_language)
        chunk_seconds = _chunk_seconds_for_profile(profile_name)
        session_preview_asr, session_preview_backend_name, session_preview_device = _resolve_preview_runtime(
            profile_settings=profile_settings,
            preview_asr=app.state.preview_asr,
            preview_backend_name=app.state.preview_asr_backend_name,
            preview_device=getattr(app.state, "preview_asr_device", None),
            formal_device=getattr(app.state, "formal_asr_device", "cpu"),
        )
        await ws.send_text(
            json.dumps(
                {
                    "type": "error",
                    "payload": ErrorPayload(
                        code="performance_requires_qwen",
                        message=performance_warning,
                    ).model_dump(),
                }
            )
        )

    try:
        audio_source = _build_audio_source(
            source,
            chunk_seconds=chunk_seconds,
            mic_device=audio_device,
            speaker_name=loopback_device,
        )
    except Exception as exc:
        await ws.send_text(
            json.dumps(
                {
                    "type": "error",
                    "payload": ErrorPayload(code="bad_source", message=str(exc)).model_dump(),
                }
            )
        )
        await ws.close()
        return

    # Continuous previews require a dedicated model. A desktop session may
    # still use the idle shared model for one provisional opening caption.
    if session_preview_backend_name == "shared":
        profile_settings["fast_preview_enabled"] = False

    # Speaker diarization is shared across sessions; reset its accumulated
    # speaker state so labels start fresh for this meeting.
    session_diarizer = getattr(app.state, "diarizer", None)
    if session_diarizer is not None:
        try:
            session_diarizer.reset()
        except Exception as exc:
            logger.warning("diarizer reset failed: %s", exc)

    config = SessionConfig(
        audio_source=audio_source,
        audio_source_name=source,
        audio_chunk_seconds=chunk_seconds,
        runtime_profile=profile_name,
        asr=app.state.asr,
        diarizer=session_diarizer,
        preview_asr=session_preview_asr,
        initial_preview_enabled=(
            bool(os.environ.get("MEETINGBRO_DESKTOP_TOKEN"))
            and profile_name == "balanced"
            and session_preview_backend_name == "shared"
            and app.state.formal_asr_device == "cpu"
        ),
        preview_asr_backend_name=session_preview_backend_name,
        hardware_profile_label=getattr(app.state.hardware_profile, "label", "unknown"),
        hardware_summary=getattr(app.state.hardware_profile, "summary", None),
        formal_asr_device=getattr(app.state, "formal_asr_device", "cpu"),
        preview_asr_device=session_preview_device,
        compute_gpu_available=getattr(app.state.hardware_profile, "ctranslate2_cuda_available", False),
        preview_asr_fallback_on_error=_env_bool(
            "MEETINGBRO_PREVIEW_FALLBACK_ON_ERROR",
            session_preview_backend_name != "qwen3",
        ),
        summarizer=LLMSummarizer(),
        translator=LLMTranslator(),
        storage=app.state.storage,
        forced_language=forced_language,
        summary_language=summary_lang,
        live_translation_language=None,
        asr_accumulation_seconds=float(profile_settings["asr_accumulation_seconds"]),
        silence_rms_threshold=_env_float("MEETINGBRO_SILENCE_RMS_THRESHOLD", 0.002),
        asr_overlap_seconds=_env_float("MEETINGBRO_ASR_OVERLAP_SECONDS", 0.0),
        vocabulary_hint=vocabulary_hint or os.environ.get("MEETINGBRO_VOCABULARY_HINT") or None,
        suspicious_segment_no_speech_prob=_env_float(
            "MEETINGBRO_SUSPICIOUS_SEGMENT_NO_SPEECH_PROB",
            0.6,
        ),
        suspicious_segment_avg_logprob=_env_float(
            "MEETINGBRO_SUSPICIOUS_SEGMENT_AVG_LOGPROB",
            -0.9,
        ),
        suspicious_segment_compression_ratio=_env_float(
            "MEETINGBRO_SUSPICIOUS_SEGMENT_COMPRESSION_RATIO",
            2.1,
        ),
        asr_retry_enabled=_env_bool("MEETINGBRO_ASR_RETRY_ENABLED", True),
        asr_safeguard_enabled=_env_bool("MEETINGBRO_ASR_SAFEGUARD_ENABLED", True),
        asr_safeguard_rtf_threshold=_env_float("MEETINGBRO_ASR_SAFEGUARD_RTF_THRESHOLD", 0.9),
        asr_safeguard_cooldown_windows=_env_int("MEETINGBRO_ASR_SAFEGUARD_COOLDOWN_WINDOWS", 5),
        asr_early_flush_enabled=bool(profile_settings["asr_early_flush_enabled"]),
        asr_early_flush_min_seconds=float(profile_settings["asr_early_flush_min_seconds"]),
        silence_commit_min_confidence=float(profile_settings["silence_commit_min_confidence"]),
        silence_commit_min_duration_seconds=float(profile_settings["silence_commit_min_duration_seconds"]),
        denoise_enabled=_env_bool("MEETINGBRO_DENOISE_ENABLED", False),
        denoise_strength=_env_float("MEETINGBRO_DENOISE_STRENGTH", 1.1),
        denoise_noise_update_rms_threshold=_env_float(
            "MEETINGBRO_DENOISE_NOISE_UPDATE_RMS_THRESHOLD",
            0.02,
        ),
        audio_conditioning_enabled=_env_bool("MEETINGBRO_AUDIO_CONDITIONING_ENABLED", True),
        audio_conditioning_target_rms=_env_float("MEETINGBRO_AUDIO_CONDITIONING_TARGET_RMS", 0.035),
        audio_conditioning_min_rms=_env_float("MEETINGBRO_AUDIO_CONDITIONING_MIN_RMS", 0.003),
        audio_conditioning_max_gain=_env_float("MEETINGBRO_AUDIO_CONDITIONING_MAX_GAIN", 2.5),
        audio_conditioning_peak_limit=_env_float("MEETINGBRO_AUDIO_CONDITIONING_PEAK_LIMIT", 0.98),
        pre_vad_enabled=bool(profile_settings["pre_vad_enabled"]),
        pre_vad_conditioning_enabled=_env_bool("MEETINGBRO_PRE_VAD_CONDITIONING_ENABLED", True),
        pre_vad_conditioning_target_rms=_env_float("MEETINGBRO_PRE_VAD_CONDITIONING_TARGET_RMS", 0.03),
        pre_vad_conditioning_min_rms=_env_float("MEETINGBRO_PRE_VAD_CONDITIONING_MIN_RMS", 0.001),
        pre_vad_conditioning_max_gain=_env_float("MEETINGBRO_PRE_VAD_CONDITIONING_MAX_GAIN", 4.0),
        pre_vad_threshold=_env_float("MEETINGBRO_PRE_VAD_THRESHOLD", 0.30),
        pre_vad_energy_rms_threshold=_env_float("MEETINGBRO_PRE_VAD_ENERGY_RMS_THRESHOLD", 0.005),
        pre_vad_trailing_silence_seconds=float(profile_settings["pre_vad_trailing_silence_seconds"]),
        pre_vad_adaptive_trailing_silence_enabled=bool(profile_settings["pre_vad_adaptive_trailing_silence_enabled"]),
        pre_vad_adaptive_fast_trailing_silence_seconds=float(profile_settings["pre_vad_adaptive_fast_trailing_silence_seconds"]),
        pre_vad_max_segment_seconds=_env_float("MEETINGBRO_PRE_VAD_MAX_SEGMENT_SECONDS", 8.0),
        rolling_window_seconds=float(profile_settings["rolling_window_seconds"]),
        refinement_interval_seconds=float(profile_settings["refinement_interval_seconds"]),
        refinement_window_seconds=_env_float("MEETINGBRO_REFINEMENT_WINDOW_SECONDS", 0.0),
        summary_tail_seconds=float(profile_settings["summary_tail_seconds"]),
        min_segments_for_refinement=int(profile_settings["min_segments_for_refinement"]),
        rolling_interval_seconds=float(profile_settings["rolling_interval_seconds"]),
        memory_interval_seconds=float(profile_settings["memory_interval_seconds"]),
        cumulative_interval_seconds=float(profile_settings["cumulative_interval_seconds"]),
        min_segments_for_rolling=int(profile_settings["min_segments_for_rolling"]),
        min_segments_for_memory=int(profile_settings["min_segments_for_memory"]),
        min_segments_for_cumulative=int(profile_settings["min_segments_for_cumulative"]),
        weak_speech_rescue_enabled=bool(profile_settings["weak_speech_rescue_enabled"]),
        weak_speech_rescue_rms_min=_env_float("MEETINGBRO_WEAK_SPEECH_RESCUE_RMS_MIN", 0.0008),
        weak_speech_rescue_rms_max=_env_float("MEETINGBRO_WEAK_SPEECH_RESCUE_RMS_MAX", 0.02),
        weak_speech_rescue_fast_window_seconds=float(profile_settings["weak_speech_rescue_fast_window_seconds"]),
        resource_governor_policy=str(profile_settings["resource_governor_policy"]),
        resource_pressure_rtf_threshold=float(profile_settings["resource_pressure_rtf_threshold"]),
        resource_critical_rtf_threshold=float(profile_settings["resource_critical_rtf_threshold"]),
        resource_pressure_backlog_seconds=float(profile_settings["resource_pressure_backlog_seconds"]),
        resource_critical_backlog_seconds=float(profile_settings["resource_critical_backlog_seconds"]),
        weak_speech_rescue_window_seconds=_env_float("MEETINGBRO_WEAK_SPEECH_RESCUE_WINDOW_SECONDS", 6.0),
        weak_speech_rescue_cooldown_seconds=_env_float("MEETINGBRO_WEAK_SPEECH_RESCUE_COOLDOWN_SECONDS", 8.0),
        language_lock_enabled=bool(profile_settings["language_lock_enabled"]),
        live_translation_backfill_limit=int(profile_settings["live_translation_backfill_limit"]),
        live_translation_max_pending=int(profile_settings["live_translation_max_pending"]),
        live_translation_safeguard_max_pending=int(profile_settings["live_translation_safeguard_max_pending"]),
        audio_input_queue_max_seconds=_env_float("MEETINGBRO_AUDIO_INPUT_QUEUE_MAX_SECONDS", 8.0),
        audio_input_queue_warning_seconds=_env_float("MEETINGBRO_AUDIO_INPUT_QUEUE_WARNING_SECONDS", 3.0),
        fast_preview_enabled=bool(profile_settings["fast_preview_enabled"]),
        fast_preview_interval_seconds=_env_float("MEETINGBRO_FAST_PREVIEW_INTERVAL_SECONDS", 0.5),
        fast_preview_window_seconds=_env_float("MEETINGBRO_FAST_PREVIEW_WINDOW_SECONDS", 3.0),
        fast_preview_max_backlog_seconds=_env_float("MEETINGBRO_FAST_PREVIEW_MAX_BACKLOG_SECONDS", 0.5),
        fast_preview_max_asr_realtime_factor=_env_float("MEETINGBRO_FAST_PREVIEW_MAX_ASR_RTF", 0.65),
        fast_preview_min_rms=_env_float("MEETINGBRO_FAST_PREVIEW_MIN_RMS", 0.002),
        qwen_orphan_max_age_seconds=_env_float("MEETINGBRO_QWEN_ORPHAN_MAX_AGE_SECONDS", 2.0),
        qwen_startup_draft_enabled=_env_bool("MEETINGBRO_QWEN_STARTUP_DRAFT_ENABLED", True),
        qwen_startup_draft_window_seconds=_env_float("MEETINGBRO_QWEN_STARTUP_DRAFT_WINDOW_SECONDS", 20.0),
        qwen_startup_draft_grace_seconds=_env_float("MEETINGBRO_QWEN_STARTUP_DRAFT_GRACE_SECONDS", 1.2),
        qwen_targeted_retry_enabled=_env_bool("MEETINGBRO_QWEN_TARGETED_RETRY_ENABLED", True),
        qwen_targeted_retry_margin_seconds=_env_float("MEETINGBRO_QWEN_TARGETED_RETRY_MARGIN_SECONDS", 0.35),
        qwen_targeted_retry_max_audio_seconds=_env_float("MEETINGBRO_QWEN_TARGETED_RETRY_MAX_AUDIO_SECONDS", 5.0),
        preview_stale_tolerance_seconds=_env_float("MEETINGBRO_PREVIEW_STALE_TOLERANCE_SECONDS", 0.30),
        asr_executor_workers=_env_int(
            "MEETINGBRO_ASR_EXECUTOR_WORKERS",
            _recommended_asr_executor_workers(),
        ),
        preview_asr_executor_workers=_env_int(
            "MEETINGBRO_PREVIEW_ASR_EXECUTOR_WORKERS",
            _recommended_preview_asr_executor_workers(),
        ),
        summary_executor_workers=_env_int(
            "MEETINGBRO_SUMMARY_EXECUTOR_WORKERS",
            _recommended_summary_executor_workers(),
        ),
        translation_executor_workers=_env_int(
            "MEETINGBRO_TRANSLATION_EXECUTOR_WORKERS",
            _recommended_translation_executor_workers(),
        ),
    )
    manager = SessionManager(config)
    await manager.start()
    logger.info(
        "session ws accepted meeting_id=%s source=%s profile=%s chunk=%.2fs accum=%.2fs",
        manager.meeting_id,
        source,
        profile_name,
        chunk_seconds,
        config.asr_accumulation_seconds,
    )

    forward_task = asyncio.create_task(_forward_events(manager, ws))
    stop_requested = False

    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
            except json.JSONDecodeError:
                continue
            if data.get("type") == "save_note":
                payload = data.get("payload") or {}
                content = (payload.get("content") or "").strip()
                if content or payload.get("source_type") == "bookmark":
                    note = manager.save_note(
                        content=content,
                        source_type=payload.get("source_type"),
                        source_id=payload.get("source_id"),
                    )
                    await ws.send_text(
                        json.dumps(
                            {"type": "note_saved", "payload": note.model_dump(mode="json")}
                        )
                    )
            elif data.get("type") == "update_settings":
                payload = data.get("payload") or {}
                next_summary_language = payload.get("summary_language")
                summary_lang = (
                    next_summary_language
                    if next_summary_language in ("zh", "en", "de")
                    else None
                )
                next_profile = normalize_runtime_profile(payload.get("runtime_profile") or manager._cfg.runtime_profile)
                forced_language = payload.get("forced_language")
                if forced_language == "auto":
                    forced_language = None
                elif forced_language not in (None, "zh", "en", "de"):
                    forced_language = manager._cfg.forced_language
                live_translation_language = payload.get("subtitle_language")
                if next_profile == "summary_only":
                    live_translation_language = None
                if live_translation_language == "off":
                    live_translation_language = None
                elif live_translation_language not in (None, "zh", "en", "de"):
                    live_translation_language = manager._cfg.live_translation_language
                if next_profile == "summary_only":
                    live_translation_language = None
                next_profile_settings = _runtime_settings_from_profile(next_profile)
                next_profile_settings["language_lock_enabled"] = _language_lock_enabled_for_speech(forced_language)
                next_chunk_seconds = _chunk_seconds_for_profile(next_profile)
                if _should_load_preview_asr(
                    profile_settings=next_profile_settings,
                    preview_backend_name=getattr(app.state, "preview_asr_backend_name", "shared"),
                ):
                    await _ensure_preview_asr_loaded(app, profile_name=next_profile)
                next_preview_asr, next_preview_backend_name, next_preview_device = _resolve_preview_runtime(
                    profile_settings=next_profile_settings,
                    preview_asr=app.state.preview_asr,
                    preview_backend_name=app.state.preview_asr_backend_name,
                    preview_device=getattr(app.state, "preview_asr_device", None),
                    formal_device=getattr(app.state, "formal_asr_device", "cpu"),
                )
                next_profile, performance_warning = _enforce_performance_requires_qwen(
                    next_profile,
                    preview_backend_name=next_preview_backend_name,
                )
                if performance_warning is not None:
                    next_profile_settings = _runtime_settings_from_profile(next_profile)
                    next_profile_settings["language_lock_enabled"] = _language_lock_enabled_for_speech(forced_language)
                    next_chunk_seconds = _chunk_seconds_for_profile(next_profile)
                    next_preview_asr, next_preview_backend_name, next_preview_device = _resolve_preview_runtime(
                        profile_settings=next_profile_settings,
                        preview_asr=app.state.preview_asr,
                        preview_backend_name=app.state.preview_asr_backend_name,
                        preview_device=getattr(app.state, "preview_asr_device", None),
                        formal_device=getattr(app.state, "formal_asr_device", "cpu"),
                    )
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "error",
                                "payload": ErrorPayload(
                                    code="performance_requires_qwen",
                                    message=performance_warning,
                                ).model_dump(),
                            }
                        )
                    )
                # No dedicated preview model → disable preview rather than run a
                # shared-model preview (mirrors the session-start guard).
                if next_preview_backend_name == "shared":
                    next_profile_settings["fast_preview_enabled"] = False
                next_vocabulary_hint = payload.get("vocabulary_hint", manager._cfg.vocabulary_hint)
                if next_vocabulary_hint is not None:
                    next_vocabulary_hint = str(next_vocabulary_hint).strip() or None
                next_source = payload.get("source")
                next_audio_device = payload.get("audio_device", audio_device)
                next_loopback_device = payload.get("loopback_device", loopback_device)
                profile_changed = next_profile != manager._cfg.runtime_profile
                chunk_changed = abs(next_chunk_seconds - manager._cfg.audio_chunk_seconds) > 1e-6
                device_changed = next_audio_device != audio_device or next_loopback_device != loopback_device
                effective_source = next_source or source
                # The clip has its own chunk size and no devices. Rebuilding it rewinds playback.
                if effective_source and not (source == effective_source == "sample") and (
                    next_source != source or device_changed or (profile_changed and chunk_changed)
                ):
                    try:
                        next_audio_source = _build_audio_source(
                            effective_source,
                            chunk_seconds=next_chunk_seconds,
                            mic_device=next_audio_device,
                            speaker_name=next_loopback_device,
                        )
                    except Exception as exc:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "error",
                                    "payload": ErrorPayload(code="bad_source", message=str(exc)).model_dump(),
                                }
                            )
                        )
                    else:
                        manager.update_audio_source(
                            next_audio_source,
                            source_name=effective_source,
                            chunk_seconds=next_chunk_seconds,
                        )
                        source = effective_source
                        audio_device = next_audio_device
                        loopback_device = next_loopback_device
                manager.update_preview_runtime(
                    preview_asr=next_preview_asr,
                    preview_asr_backend_name=next_preview_backend_name,
                    preview_asr_device=next_preview_device,
                    preview_asr_fallback_on_error=_env_bool(
                        "MEETINGBRO_PREVIEW_FALLBACK_ON_ERROR",
                        next_preview_backend_name != "qwen3",
                    ),
                )
                manager.update_runtime_settings(
                    forced_language=forced_language,
                    summary_language=summary_lang,
                    live_translation_language=live_translation_language,
                    vocabulary_hint=next_vocabulary_hint,
                    runtime_profile=next_profile,
                    runtime_settings={
                        **next_profile_settings,
                        "audio_chunk_seconds": next_chunk_seconds,
                    },
                )
            elif data.get("type") == "pause":
                await manager.pause()
            elif data.get("type") == "resume":
                await manager.resume()
            elif data.get("type") == "request_summary":
                payload = data.get("payload") or {}
                summary_type = payload.get("summary_type")
                if summary_type in {"rolling_summary", "cumulative_meeting_summary"}:
                    await manager.request_summary(summary_type)
            elif data.get("type") == "stop":
                stop_requested = True
                break
    except WebSocketDisconnect:
        pass
    finally:
        await manager.stop(graceful=stop_requested)
        forward_task.cancel()
        try:
            await forward_task
        except (asyncio.CancelledError, Exception):
            pass
        try:
            await ws.close()
        except Exception:
            pass


def run() -> None:
    # Host/port are read from the environment so the Electron supervisor (or a
    # manual launcher) can pick a free port without code changes. Defaults match
    # the historical hardcoded values.
    uvicorn.run(
        app,
        host=os.environ.get("MEETINGBRO_HOST", "127.0.0.1"),
        port=_env_int("MEETINGBRO_PORT", 8765),
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    run()
