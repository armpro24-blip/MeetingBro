import hmac
import os
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from meetingbro.desktop_guard import install_desktop_guard

TOKEN = "ab" * 32
AUTH = {"X-MeetingBro-Token": TOKEN}


def client(token=TOKEN):
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    env = {} if token is None else {"MEETINGBRO_DESKTOP_TOKEN": token}
    with patch.dict(os.environ, env, clear=True):
        install_desktop_guard(app)

    @app.get("/health")
    @app.delete("/meetings/example")
    async def endpoint():
        return {"ready": True}

    @app.websocket("/ws/session")
    async def session(ws: WebSocket):
        await ws.accept()
        await ws.send_text("connected")

    return TestClient(app)


class DesktopGuardTests(TestCase):
    def test_api_and_socket_require_token_even_with_matching_origin(self):
        with client() as api:
            for headers in ({"Origin": "null"}, {"X-MeetingBro-Token": "incorrect"}):
                with self.subTest(headers=headers):
                    self.assertEqual(api.delete("/meetings/example", headers=headers).status_code, 403)
                    with self.assertRaises(WebSocketDisconnect) as denied:
                        with api.websocket_connect("/ws/session", headers=headers):
                            self.fail("unexpected connection")
                    self.assertEqual(denied.exception.code, 1008)
            self.assertEqual(api.delete("/meetings/example", headers=AUTH).status_code, 200)
            with api.websocket_connect("/ws/session", headers=AUTH) as ws:
                self.assertEqual(ws.receive_text(), "connected")

    def test_health_proof_grants_no_api_access(self):
        with client() as api:
            self.assertEqual(api.get("/health").status_code, 403)
            probe = {"X-MeetingBro-Health": hmac.digest(TOKEN.encode(), b"probe", "sha256").hex()}
            response = api.get("/health", headers=probe)
            self.assertTrue(response.json()["ready"])
            self.assertEqual(response.headers["X-MeetingBro-Health"],
                             hmac.digest(TOKEN.encode(), b"response", "sha256").hex())
            self.assertEqual(api.delete("/meetings/example", headers=probe).status_code, 403)

    def test_preflight_does_not_authorize_delete(self):
        with client() as api:
            headers = {"Origin": "null", "Access-Control-Request-Method": "DELETE"}
            self.assertEqual(api.options("/meetings/example", headers=headers).status_code, 200)
            self.assertEqual(api.delete("/meetings/example", headers=headers).status_code, 403)

    def test_development_unchanged(self):
        with client(None) as api:
            self.assertEqual(api.delete("/meetings/example").status_code, 200)
            with api.websocket_connect("/ws/session") as ws:
                self.assertEqual(ws.receive_text(), "connected")
