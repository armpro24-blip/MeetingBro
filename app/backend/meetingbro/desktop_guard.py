"""Authenticate packaged desktop requests before API or WebSocket dispatch."""

import hmac
import os

from fastapi import FastAPI
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def install_desktop_guard(app: FastAPI) -> None:
    """Install after CORS; development launches have no desktop token."""
    token = os.environ.get("MEETINGBRO_DESKTOP_TOKEN")
    if token is not None:
        if not token:
            raise ValueError("Empty desktop token")
        app.add_middleware(_DesktopGuard, token=token.encode("ascii"))


class _DesktopGuard:
    def __init__(self, app: ASGIApp, token: bytes) -> None:
        self.app = app
        self.token = token
        self.probe = hmac.digest(token, b"probe", "sha256").hex().encode()
        self.response = hmac.digest(token, b"response", "sha256").hex()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        if hmac.compare_digest(headers.get("x-meetingbro-token", "").encode(), self.token):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})

        # CORSMiddleware handles preflight without dispatching to an endpoint.
        if scope["method"] == "OPTIONS" and "origin" in headers and "access-control-request-method" in headers:
            return await self.app(scope, receive, send)
        if (scope["method"] == "GET" and scope["path"] == "/health"
                and hmac.compare_digest(headers.get("x-meetingbro-health", "").encode(), self.probe)):
            async def confirm(message: Message) -> None:
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message)["X-MeetingBro-Health"] = self.response
                await send(message)

            return await self.app(scope, receive, confirm)
        await Response(status_code=403)(scope, receive, send)
