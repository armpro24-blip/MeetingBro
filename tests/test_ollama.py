import asyncio
import json
import os
from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import Mock, patch

from meetingbro import main
from meetingbro.schemas import TranscriptSegment
from meetingbro.summarization.llm import LLMSummarizer
from meetingbro.translation.llm import LLMTranslator

MODEL = "example:3b"
TAG = {"name": MODEL, "details": {"format": "gguf"}}
TAGS = {"models": [TAG]}
SHOW = {"details": TAG["details"], "model_info": {"general.architecture": "example"},
        "capabilities": ["completion"]}
CHAT = {"message": {"content": "Synthetic answer"}}


def response(data, status=200):
    result = Mock(status=status)
    result.read.return_value = json.dumps(data).encode()
    return result


class OllamaTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "MEETINGBRO_LLM_PROVIDER": "ollama", "MEETINGBRO_LLM_MODEL": MODEL,
            "MEETINGBRO_LLM_API_KEY": "fake-secret", "MEETINGBRO_LLM_BASE_URL": "https://invalid",
            "ANTHROPIC_API_KEY": "fake-secret", "OPENAI_API_KEY": "fake-secret",
            "LONGCAT_API_KEY": "fake-secret", "HTTP_PROXY": "http://invalid",
        }, clear=True))
        self.enterContext(patch("meetingbro.llm.openai_compatible._load_dotenv_if_present"))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("unexpected URL")))
        self.connect = self.enterContext(patch("meetingbro.llm.ollama.HTTPConnection"))
        self.conn = self.connect.return_value
        self.segments = [TranscriptSegment(
            id="1", meeting_id="test", start_time=0, end_time=1, text="Synthetic meeting.",
            original_language="en", confidence=1, created_at=datetime.now(timezone.utc),
        )]

    def test_discovery_filters_remote_aliases_and_non_chat_models(self):
        tags = [TAG, TAG, dict(TAG, name="service:cloud"), dict(TAG, name="test:80b-cloud"),
                dict(TAG, name="alias", remote_host="https://invalid"),
                dict(TAG, name="bad", model="other:cloud"), dict(TAG, name="https://invalid"),
                dict(TAG, name="alias2"), dict(TAG, name="embed"), {}]
        self.conn.getresponse.side_effect = [
            response({"models": tags}), response(dict(SHOW, remote_model="other")),
            response(dict(SHOW, capabilities=["embedding"])), response(SHOW),
        ]
        self.assertEqual(main.ollama_models(), {"models": [MODEL]})
        self.assertEqual([c.args[1] for c in self.conn.request.call_args_list],
                         ["/api/tags", "/api/show", "/api/show", "/api/show"])

    def test_keyless_test_summary_refinement_and_finalization(self):
        final = '{"highlights":[1]}'
        self.conn.getresponse.side_effect = [
            response(data) for answer in [CHAT, CHAT, CHAT, {"message": {"content": final}}]
            for data in [TAGS, SHOW, answer]
        ]
        llm = LLMSummarizer()
        config = asyncio.run(main.get_config())
        self.assertIsNone(config["llm_key_masked"])
        self.assertIsNone(config["llm_base_url"])
        self.assertEqual(LLMTranslator().translate("hello", source_language="en", target_language="de"),
                         "[untranslated:en→de] hello")
        self.connect.assert_not_called()
        for key in list(os.environ):
            if key.endswith("_API_KEY"):
                del os.environ[key]
        llm = LLMSummarizer()
        req = main.TestLlmRequest(provider="ollama", model=MODEL)
        self.assertTrue(asyncio.run(main.test_llm(req))["ok"])
        for kind in ("rolling_summary", "refined_transcript"):
            self.assertEqual(llm.summarize(self.segments, kind=kind, language="en"), "Synthetic answer")
            self.assertIsNone(llm.last_error)
        notes = llm.finalize_meeting(self.segments, language="en")
        self.assertIn("[0.0-1.0] Synthetic meeting.", notes["final_summary"])
        self.assertIn("format", json.loads(self.conn.request.call_args.args[2]))
        for call in self.connect.call_args_list:
            self.assertEqual(call.args, ("127.0.0.1", 11434))
        for call in self.conn.request.call_args_list:
            self.assertNotIn("authorization", str(call).lower())
            self.assertNotIn("fake-secret", str(call))
            if call.args[1] == "/api/chat":
                self.assertEqual(json.loads(call.args[2])["model"], MODEL)
        self.assertIn("Synthetic meeting.", self.conn.request.call_args.args[2])

    def test_bad_selection_returns_source_without_retry_or_provider_text(self):
        for raw in ('private', '{"highlights":[2]}', '{"highlights":[true]}',
                    '{"highlights":[1],"assignee":"private"}', '{"highlights":[]}'):
            with self.subTest(raw=raw):
                self.conn.reset_mock()
                self.conn.getresponse.side_effect = [
                    response(TAGS), response(SHOW), response({"message": {"content": raw}}),
                ]
                llm = LLMSummarizer()
                result = llm.finalize_meeting(self.segments, language="en")
                self.assertIn("Synthetic meeting.", result["final_summary"])
                self.assertIsNotNone(llm.last_error)
                self.assertNotIn("private", str(result) + llm.last_error)
                self.assertEqual(self.conn.request.call_count, 3)

    def test_actions_are_quotes_not_inferred_assignments(self):
        self.conn.getresponse.side_effect = [
            response(TAGS), response(SHOW), response({"message": {"content": '{"highlights":[1,1]}'}}),
        ]
        line = "I will send the updated drawing on Friday."
        self.segments[0].text = line
        notes = LLMSummarizer().finalize_meeting(self.segments, language="en")
        self.assertEqual(notes["action_items"], [{"text": line, "assignee": None, "due": None}])
        self.assertEqual(len(notes["chapters"]), 1)
        self.assertEqual(notes["chapters"][0]["time_end"], 1)

    def test_missing_or_changed_model_never_receives_meeting(self):
        for replies in [
            [response({"models": []})], [response(TAGS), response(dict(SHOW, remote_host="invalid"))],
            [response(TAGS), response({})], [response("private", 307)], [TimeoutError("private")],
        ]:
            with self.subTest(replies=replies):
                self.conn.reset_mock()
                self.conn.getresponse.side_effect = replies
                llm = LLMSummarizer()
                llm.summarize(self.segments, kind="rolling_summary", language="en")
                self.assertTrue(llm.last_error)
                self.assertNotIn("private", llm.last_error)
                self.assertIsNotNone(llm.last_fallback)
                self.assertNotIn("Synthetic meeting", str(self.conn.request.call_args_list))
                self.assertEqual(self.conn.request.call_count, len(replies))

    def test_overlapping_success_cannot_hide_local_failure(self):
        llm = LLMSummarizer()
        manager = main.SessionManager(main.SessionConfig(None, None, llm, None, Mock()))
        self.addCleanup(manager._shutdown_executors)
        self.conn.getresponse.side_effect = [response({"models": []}), response(TAGS), response(SHOW), response(CHAT)]
        previous = llm.last_fallback
        llm.summarize(self.segments, kind="rolling_summary", language="en")
        llm.summarize(self.segments, kind="refined_transcript", language="en")
        self.assertIsNone(llm.last_error)
        asyncio.run(manager._maybe_emit_llm_error(previous))
        warning = manager._event_queue.get_nowait()
        self.assertIn("offline mode", str(warning))
        self.assertIn("Ollama", str(warning))

    def test_chat_redirect_and_errors_never_forward_or_echo(self):
        for status in (307, 500, 200):
            with self.subTest(status=status):
                self.conn.reset_mock()
                self.conn.getresponse.side_effect = [
                    response(TAGS), response(SHOW), response({"error": "private"}, status),
                ]
                req = main.TestLlmRequest(provider="ollama", model=MODEL, base_url="https://invalid")
                result = asyncio.run(main.test_llm(req))
                self.assertFalse(result["ok"])
                self.assertNotIn("private", result["error"])
                self.assertEqual(self.conn.request.call_count, 3)

    def test_offline_overrides_ambient_keys_and_legacy_compatible_keeps_key_requirement(self):
        os.environ["MEETINGBRO_LLM_PROVIDER"] = "offline"
        self.assertIsNone(LLMSummarizer()._ensure_client())
        self.assertIsNone(LLMTranslator()._ensure_client())
        self.assertFalse(asyncio.run(main.test_llm(main.TestLlmRequest()))["ok"])
        del os.environ["MEETINGBRO_LLM_PROVIDER"]
        self.assertEqual(LLMSummarizer()._ensure_client(), "openai_compatible")
        self.connect.assert_not_called()
