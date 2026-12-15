"""Bound annotation HTTP request bodies before JSON or form decoding."""

from contextvars import ContextVar

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Read by the request models (serving.api) while FastAPI validates the body, which happens in
# this middleware's task; None outside an annotation request.
mention_cap: ContextVar[int | None] = ContextVar("mention_cap", default=None)

_ANNOTATION_PATHS = {"/disambiguate", "/disambiguate/batch", "/disambiguate/nif", "/AGDISTIS"}


def _annotation_route(scope: Scope) -> bool:
    if scope["type"] != "http" or scope["method"] != "POST":
        return False
    path, root = scope["path"], scope.get("root_path", "")
    if path == root or path.startswith(root + "/"):
        path = path[len(root) :]
    return path.rstrip("/") in _ANNOTATION_PATHS


class AnnotationBodyLimit:
    def __init__(self, app: ASGIApp, limit: int, max_mentions: int | None = None) -> None:
        self.app = app
        self.limit = limit
        self.max_mentions = max_mentions

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not _annotation_route(scope):
            await self.app(scope, receive, send)
            return
        body: bytearray | None = bytearray()
        try:
            async for chunk in Request(scope, receive).stream():
                if len(body) + len(chunk) > self.limit:
                    error = f"body exceeds {self.limit} bytes (LINCE_MAX_REQUEST_BYTES)"
                    await JSONResponse({"detail": error}, status_code=413)(scope, receive, send)
                    return
                body.extend(chunk)
        except ClientDisconnect:
            return

        async def replay() -> Message:
            nonlocal body
            if body is None:
                return await receive()
            message = {"type": "http.request", "body": bytes(body)}
            body = None
            return message

        token = mention_cap.set(self.max_mentions)
        try:
            await self.app(scope, replay, send)
        finally:
            mention_cap.reset(token)
