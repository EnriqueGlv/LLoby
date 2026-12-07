"""Tests for the public OpenAI-compatible and status routes."""

import tomllib
import time
from pathlib import Path

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient


def test_status_endpoints(make_server):
    server = make_server()
    with TestClient(server.app) as client:
        project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with project_file.open("rb") as file:
            expected_version = tomllib.load(file)["project"]["version"]
        assert client.get("/").json()["message"] == (
            f"LLoby v{expected_version} is Running !"
        )

        status = client.get("/status/json")
        assert status.status_code == 200
        assert status.json() == [
            {
                "node": "fake-node-0",
                "status": "DOWN",
                "model": "None",
                "jobid": "None",
                "timeout": "--:--:--",
                "concu": "0",
                "maxreqs": "2",
            },
            {
                "node": "fake-node-1",
                "status": "DOWN",
                "model": "None",
                "jobid": "None",
                "timeout": "--:--:--",
                "concu": "0",
                "maxreqs": "2",
            },
        ]
        assert "Worker" in client.get("/status/txt").text
        html = client.get("/status")
        assert html.status_code == 200
        assert 'href="status.css"' in html.text

        css = client.get("/status.css")
        assert css.status_code == 200
        assert css.headers["content-type"].startswith("text/css")
        assert ".status-down" in css.text


def test_authenticated_status_shows_active_user_request_without_auth(
    make_server, tmp_path
):
    token_file = tmp_path / "owui-token"
    token_file.write_text("test-shared-secret")
    server = make_server(
        security={
            "use_owui_creds": True,
            "owui_token_file": str(token_file),
        }
    )
    server.active_requests["request-1"] = {
        "worker": "fake-node-1",
        "user": "alice",
        "path": "/v1/chat/completions",
        "started_at": time.monotonic() - 3.2,
    }

    with TestClient(server.app) as client:
        response = client.get("/status/json")
        assert response.status_code == 200
        workers = response.json()
        assert workers[0]["requests"] == []
        assert workers[1]["requests"][0]["user"] == "alice"
        assert workers[1]["requests"][0]["path"] == "/v1/chat/completions"
        assert workers[1]["requests"][0]["duration_seconds"] >= 3.2

        html = client.get("/status")
        assert "Users / requests" in html.text

        raw = client.get("/status/txt")
        assert "alice /v1/chat/completions" in raw.text


def test_models_route_caches_successful_backend_response(make_server, monkeypatch):
    server = make_server()
    calls = []

    async def forward_info(path, request):
        calls.append(path)
        return JSONResponse(
            {"object": "list", "data": [{"id": "model-a", "object": "model"}]}
        )

    monkeypatch.setattr(server, "forward_info_request", forward_info)
    with TestClient(server.app) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == "model-a"
        assert client.get("/v1/models").json()["data"][0]["id"] == "model-a"

    assert calls == ["v1/models"]


def test_openai_post_validates_path_and_model(make_server, monkeypatch):
    server = make_server()
    server.ollama_v1_models = JSONResponse(
        {"data": [{"id": "model-a", "object": "model"}]}
    )
    forwarded = []

    async def forward_llm(path, request, model):
        forwarded.append((path, model))
        return JSONResponse({"ok": True})

    monkeypatch.setattr(server, "forward_llm_request", forward_llm)
    with TestClient(server.app) as client:
        assert client.post("/v1/chat/completions", json={}).status_code == 400
        assert (
            client.post(
                "/v1/chat/completions", json={"model": "missing"}
            ).status_code
            == 400
        )
        assert client.post("/not-supported", json={}).status_code == 405

        response = client.post(
            "/v1/chat/completions", json={"model": "model-a"}
        )
        assert response.status_code == 200
        assert response.json() == {"ok": True}

    assert forwarded == [("v1/chat/completions", "model-a")]
