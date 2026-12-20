import asyncio
from itertools import chain, repeat
from pathlib import Path
from unittest.mock import Mock

from meetingbro.asr.base import ASRSegment
from meetingbro.audio.capture import WavFileSource
from meetingbro.session import SessionConfig, SessionManager


def test_sample_ends_after_final_summary():
    async def replay():
        path = Path(__file__).resolve().parents[1] / "data/sample_en.wav"
        source = WavFileSource(path, chunk_seconds=0.5)
        asr = Mock()
        utterance = ASRSegment(0, 0.6, "Review the proposal.", "en", 0.99)
        asr.transcribe.side_effect = chain([[utterance]], repeat([]))
        summarizer = Mock(last_error=None)
        summarizer.summarize.return_value = "Proposal review"
        summarizer.finalize_meeting.return_value = {"final_summary": "Proposal reviewed."}
        storage = Mock()
        manager = SessionManager(SessionConfig(
            audio_source=source, audio_source_name="sample", asr=asr,
            summarizer=summarizer, translator=Mock(), storage=storage, pre_vad_enabled=False,
            # Unpaced replay queues the entire clip before the consumer can drain it.
            audio_input_queue_max_seconds=30,
            audio_input_queue_warning_seconds=30,
        ))
        await manager.start()
        seen = []
        try:
            async for event in manager.events():
                assert event.type != "error", event.payload
                if event.type == "session_state":
                    assert event.payload["source"] == "sample"
                    seen.append(event.payload["state"])
                    if seen[-1] == "ended":
                        storage.end_meeting.assert_called_once()
                        break
                elif event.type == "summary_snapshot":
                    seen.append(event.payload["summary_type"])
            assert seen[0] == "running"
            assert "final_summary" in seen
            assert seen[-1] == "ended"
        finally:
            await manager.stop()

    asyncio.run(asyncio.wait_for(replay(), timeout=5))
