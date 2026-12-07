"""Tests for forwarding requests to a worker's UNIX-socket backend."""

import json
import logging

import pytest
from starlette.requests import Request

from server.proxy import forward_request


def make_request(method="POST", path="/echo", headers=None, body=b"payload"):
    request_headers = [
        (key.lower().encode(), value.encode())
        for key, value in (headers or {}).items()
    ]
    request_headers.append((b"content-length", str(len(body)).encode()))
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"q=one",
        "root_path": "",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "headers": request_headers,
    }
    return Request(scope, receive)


@pytest.mark.asyncio
async def test_forward_request_preserves_request_and_filters_hop_headers(
    worker_with_backend,
):
    request = make_request(
        headers={
            "X-Request-ID": "req-123",
            "Connection": "close",
            "Keep-Alive": "timeout=5",
        }
    )

    response = await forward_request(
        "echo", request, worker_with_backend, False, logging.getLogger("test-proxy")
    )
    echoed = json.loads(response.body)
    forwarded_headers = {
        key.lower(): value for key, value in echoed["headers"].items()
    }

    assert response.status_code == 200
    assert echoed["method"] == "POST"
    assert echoed["path"] == "/echo?q=one"
    assert echoed["body"] == "payload"
    assert forwarded_headers["x-request-id"] == "req-123"
    assert forwarded_headers.get("connection", "").lower() != "close"
    assert "keep-alive" not in forwarded_headers


@pytest.mark.asyncio
async def test_forward_stream_releases_worker_concurrency(worker_with_backend):
    worker = worker_with_backend
    worker.concurrency = 1
    completed = []
    request = make_request(
        path="/v1/chat/completions",
        body=b'{"stream":true}',
    )

    response = await forward_request(
        "v1/chat/completions",
        request,
        worker,
        True,
        logging.getLogger("test-proxy"),
        on_complete=lambda: completed.append(True),
    )
    assert completed == []
    chunks = [chunk async for chunk in response.body_iterator]
    if response.background is not None:
        await response.background()

    assert response.status_code == 200
    assert b"tok0" in b"".join(chunks)
    assert b"data: [DONE]" in b"".join(chunks)
    assert worker.concurrency == 0
    assert completed == [True]
