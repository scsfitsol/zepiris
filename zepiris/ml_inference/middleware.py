"""ASGI middleware for the ML inference microservice."""

from __future__ import annotations

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_TOO_LARGE_DETAIL = "request_body_too_large"


class RequestBodyLimitMiddleware:
    """Reject HTTP requests whose body exceeds ``max_body_bytes``.

    A declared ``Content-Length`` over the limit is refused before any body is
    read. Bodies without one (chunked transfer) are counted as they stream in,
    and reading stops with a 413 as soon as the limit is crossed, so the app
    never buffers more than one chunk past the limit.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be positive")
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", ()):
            if name.lower() == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = None
                if declared is not None and declared > self.max_body_bytes:
                    response = JSONResponse({"detail": REQUEST_TOO_LARGE_DETAIL}, status_code=413)
                    await response(scope, receive, send)
                    return
                break

        received = 0
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            if exceeded:
                raise HTTPException(status_code=413, detail=REQUEST_TOO_LARGE_DETAIL)
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    exceeded = True
                    raise HTTPException(status_code=413, detail=REQUEST_TOO_LARGE_DETAIL)
            return message

        await self.app(scope, limited_receive, send)
