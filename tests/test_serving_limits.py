import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from lince.serving.limits import AnnotationBodyLimit


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        ({"type": "http.request", "body": b"cd"}, "admitted"),
        ({"type": "http.request", "body": b"cde", "more_body": True}, "rejected"),
        ({"type": "http.disconnect"}, "disconnected"),
    ],
)
def test_body_limit_with_streamed_chunks(last, expected):
    messages = iter(
        [
            {"type": "http.request", "body": b"ab", "more_body": True},
            last,
            {"type": "http.disconnect"},
        ]
    )
    forwarded, response = [], []

    async def receive():
        return next(messages)

    async def send(message):
        response.append(message)

    async def downstream(scope, receive, send):
        forwarded.append(await receive())
        forwarded.append(await receive())

    app = AnnotationBodyLimit(downstream, limit=4)
    # No Content-Length header: the limit must count the actual request stream.
    scope = {"type": "http", "method": "POST", "path": "/disambiguate", "headers": []}
    asyncio.run(app(scope, receive, send))

    if expected == "admitted":
        assert forwarded == [
            {"type": "http.request", "body": b"abcd"},
            {"type": "http.disconnect"},
        ]
        assert not response
    elif expected == "rejected":
        assert not forwarded
        assert response[0]["status"] == 413
        assert b"LINCE_MAX_REQUEST_BYTES" in response[1]["body"]
        assert next(messages) == {"type": "http.disconnect"}
    else:
        assert not forwarded
        assert not response


def test_body_limit_on_annotation_route_in_mounted_app():
    app = FastAPI()
    child = FastAPI()
    child.add_middleware(AnnotationBodyLimit, limit=4)

    @child.post("/disambiguate")
    async def disambiguate(req: Request):
        return {"bytes": len(await req.body())}

    app.mount("/lince", child)
    with TestClient(app) as client:
        assert client.post("/lince/disambiguate", content=b"abcd").json() == {"bytes": 4}
        assert client.post("/lince/disambiguate", content=b"abcde").status_code == 413
