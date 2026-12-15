"""Bound annotation HTTP request bodies before JSON or form decoding."""

from contextvars import ContextVar

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Read by the request models (serving.api) while FastAPI validates the body, which happens in
# this middleware's task; None outside an annotation request.
mention_cap: ContextVar[int | None] = ContextVar("mention_cap", default=None)

_ANNOTATION_PATHS = {"/disambiguate", "/disambiguate/batch", "/disambiguate/nif", "/AGDISTIS"}


def _annotation_route(scope: Scope) -> str | None:
    if scope["type"] != "http" or scope["method"] != "POST":
        return None
    path, root = scope["path"], scope.get("root_path", "")
    if path == root or path.startswith(root + "/"):
        path = path[len(root) :]
    path = path.rstrip("/")
    return path if path in _ANNOTATION_PATHS else None


class AnnotationBodyLimit:
    def __init__(
        self,
        app: ASGIApp,
        limit: int,
        max_mentions: int | None = None,
        nif_limit: int | None = None,
    ) -> None:
        self.app = app
        self.limit = limit
        self.max_mentions = max_mentions
        self.nif_limit = nif_limit

    def _limit(self, path: str) -> tuple[int, str]:
        if path == "/disambiguate/nif" and self.nif_limit is not None:
            if self.nif_limit < self.limit:
                return self.nif_limit, "LINCE_NIF_MAX_BYTES"
        return self.limit, "LINCE_MAX_REQUEST_BYTES"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = _annotation_route(scope)
        if path is None:
            await self.app(scope, receive, send)
            return
        limit, variable = self._limit(path)
        body: bytearray | None = bytearray()
        try:
            async for chunk in Request(scope, receive).stream():
                if len(body) + len(chunk) > limit:
                    error = f"body exceeds {limit} bytes ({variable})"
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
