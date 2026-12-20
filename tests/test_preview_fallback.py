import asyncio
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI

from meetingbro import main
from meetingbro.hardware import HardwareProfile


class PreviewFallbackTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "MEETINGBRO_PREVIEW_ASR_BACKEND": "qwen3",
            "MEETINGBRO_PREVIEW_QWEN3_MODEL_DIR": str(self.model),
            "MEETINGBRO_PREVIEW_QWEN3_PROVIDER": "cuda",
            "MEETINGBRO_RUNTIME_PROFILE": "balanced",
        }, clear=True))
        self.sherpa = Mock()
        self.factory = self.sherpa.OfflineRecognizer.from_qwen3_asr
        self.enterContext(patch.dict(sys.modules, sherpa_onnx=self.sherpa))
        self.app = FastAPI()
        self.enterContext(patch.multiple(
            main, app=self.app, _load_dotenv_if_present=Mock(), Storage=Mock(),
            detect_hardware_profile=Mock(return_value=HardwareProfile(8, False)),
            FasterWhisperAdapter=Mock(), _build_diarizer=Mock(),
        ))

    def make_export(self):
        (self.model / "tokenizer").mkdir()
        for name in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx",
                     "tokenizer/vocab.json", "tokenizer/merges.txt"):
            (self.model / name).write_bytes(b"fixture")

    async def assert_shared_session(self):
        ws = AsyncMock()
        ws.receive_text.return_value = '{"type":"stop"}'
        with patch.object(main, "_build_audio_source"), patch.object(main, "SessionManager") as manager:
            manager.return_value.start = AsyncMock()
            manager.return_value.stop = AsyncMock()
            await main.session_ws(ws, source="mic", runtime_profile="performance",
                                  forced_language=None, vocabulary_hint=None)
            cfg = manager.call_args.args[0]
            self.assertEqual(cfg.runtime_profile, "balanced")
            self.assertIs(cfg.asr, self.app.state.asr)
            self.assertIsNone(cfg.preview_asr)
            self.assertFalse(cfg.fast_preview_enabled)
            self.assertEqual(cfg.preview_asr_device, "cpu")
            self.assertEqual(cfg.preview_asr_backend_name, "shared")
        self.assertEqual((await main.get_config())["preview_backend"], "shared")

    async def test_shared_overrides_stale_whisper_size(self):
        os.environ.update(MEETINGBRO_PREVIEW_ASR_BACKEND="shared",
                          MEETINGBRO_PREVIEW_WHISPER_SIZE="tiny")
        with patch.object(main, "_build_preview_asr") as build:
            async with main.lifespan(self.app):
                await self.assert_shared_session()
                build.assert_not_called()

    async def test_incomplete_export(self):
        async with main.lifespan(self.app):
            await self.assert_shared_session()
            self.factory.assert_not_called()

    async def test_legacy_whisper_size_keeps_dedicated_whisper(self):
        os.environ.pop("MEETINGBRO_PREVIEW_ASR_BACKEND")
        os.environ["MEETINGBRO_PREVIEW_WHISPER_SIZE"] = "tiny"
        async with main.lifespan(self.app):
            self.assertEqual((await main.get_config())["preview_backend"], "faster_whisper")
            self.assertEqual(main.FasterWhisperAdapter.call_args.kwargs["model_size"], "tiny")

    async def test_prewarm_off_keeps_lazy_single_initialization(self):
        self.make_export()
        os.environ["MEETINGBRO_PREVIEW_QWEN3_PREWARM"] = "0"
        async with main.lifespan(self.app):
            await main._ensure_preview_asr_loaded(self.app, profile_name="balanced")
            self.factory.assert_not_called()
            release = threading.Event()
            self.factory.side_effect = lambda **kwargs: release.wait(5)
            warm = self.app.state.preview_asr.prewarm
            loop = asyncio.get_running_loop()
            calls = [loop.run_in_executor(None, warm) for _ in range(2)]
            release.set()
            await asyncio.gather(*calls)
            self.factory.assert_called_once()

    async def test_missing_sherpa(self):
        self.make_export()
        sys.modules["sherpa_onnx"] = None
        for profile in ("balanced", "summary_only"):
            os.environ["MEETINGBRO_RUNTIME_PROFILE"] = profile
            async with main.lifespan(self.app):
                await self.assert_shared_session()

    async def test_prewarm_failure_at_startup_and_on_demand(self):
        self.make_export()
        self.factory.side_effect = RuntimeError("invalid model")
        for profile in ("balanced", "summary_only"):
            os.environ["MEETINGBRO_RUNTIME_PROFILE"] = profile
            self.factory.reset_mock()
            async with main.lifespan(self.app):
                if profile == "summary_only":
                    self.assertIsNone(self.app.state.preview_asr)
                    self.assertEqual((await main.get_config())["preview_backend"], "shared")
                else:
                    await self.app.state.preview_asr_prewarm_future
                    self.assertEqual((await main.get_config())["preview_backend"], "shared")
                await self.assert_shared_session()
                self.factory.assert_called_once()

    async def test_health_does_not_wait_for_preview_and_sessions_share_one_load(self):
        self.make_export()
        release = threading.Event()
        self.factory.side_effect = lambda **kwargs: release.wait(5)
        async with main.lifespan(self.app):
            try:
                async with asyncio.timeout(3):
                    while not (await main.health())["ready"]:
                        await asyncio.sleep(0.01)
                self.assertFalse(self.app.state.preview_asr_prewarm_future.done())
            finally:
                release.set()
            await asyncio.gather(*(main._ensure_preview_asr_loaded(self.app, profile_name="balanced")
                                   for _ in range(2)))
            self.assertEqual((await main.get_config())["preview_backend"], "qwen3")
            self.factory.assert_called_once()
