"""Tests for Ollama-compatible API routes."""

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient


def test_ollama_get_routes_forward_and_aggregate(make_server, monkeypatch):
    server = make_server("ollama")
    forwarded_info = []

    async def forward_info(path, request):
        forwarded_info.append(path)
        return JSONResponse({"path": path})

    monkeypatch.setattr(server, "forward_info_request", forward_info)
    with TestClient(server.app) as client:
        assert client.get("/api/version").json() == {"path": "api/version"}
        assert client.get("/api/tags").json() == {"path": "api/tags"}
        assert client.get("/v1/models").json() == {"path": "v1/models"}
        assert client.get("/v1/models/model-a").json() == {
            "path": "v1/models/model-a"
        }
        assert client.get("/api/ps").json() == {"models": []}

    assert forwarded_info == [
        "api/version",
        "api/tags",
        "v1/models",
        "v1/models/model-a",
    ]


def test_ollama_post_routes_forward_validate_and_reject_unknown(
    make_server, monkeypatch
):
    server = make_server("ollama")
    forwarded_info = []
    forwarded_llm = []

    async def forward_info(path, request):
        forwarded_info.append(path)
        return JSONResponse({"path": path})

    async def forward_llm(path, request, model):
        forwarded_llm.append((path, model))
        return JSONResponse({"path": path, "model": model})

    monkeypatch.setattr(server, "forward_info_request", forward_info)
    monkeypatch.setattr(server, "forward_llm_request", forward_llm)
    llm_routes = [
        "api/generate",
        "api/chat",
        "api/embed",
        "v1/chat/completions",
        "v1/completions",
        "v1/embeddings",
    ]

    with TestClient(server.app) as client:
        assert client.post("/api/show", json={"model": "model-a"}).json() == {
            "path": "api/show"
        }
        for path in llm_routes:
            response = client.post(f"/{path}", json={"model": "model-a"})
            assert response.status_code == 200
            assert response.json() == {"path": path, "model": "model-a"}

        assert client.post("/api/generate", json={}).status_code == 400
        unsupported = client.post("/api/unknown", json={})
        assert unsupported.status_code == 405
        assert unsupported.json() == {"error": "Unsupported route"}

    assert forwarded_info == ["api/show"]
    assert forwarded_llm == [(path, "model-a") for path in llm_routes]


@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        ("get", "/api/version", None),
        ("get", "/api/tags", None),
        ("get", "/v1/models", None),
        ("get", "/v1/models/model-a", None),
        ("get", "/api/ps", None),
        ("post", "/api/show", {}),
        ("post", "/api/generate", {"model": "model-a"}),
    ],
)
def test_ollama_routes_require_authentication(
    make_server, tmp_path, method, path, json_body
):
    token_file = tmp_path / "owui-token"
    token_file.write_text("test-shared-secret")
    server = make_server(
        "ollama",
        security={
            "use_owui_creds": True,
            "owui_token_file": str(token_file),
        },
    )

    with TestClient(server.app) as client:
        response = client.request(method.upper(), path, json=json_body)

    assert response.status_code == 401
    assert response.json()["code"] == "INVALID_AUTH"


def test_ollama_route_accepts_valid_openwebui_credentials(
    make_server, monkeypatch, tmp_path
):
    token_file = tmp_path / "owui-token"
    token_file.write_text("test-shared-secret")
    server = make_server(
        "ollama",
        security={
            "use_owui_creds": True,
            "owui_token_file": str(token_file),
        },
    )

    async def forward_info(path, request):
        return JSONResponse({"path": path})

    monkeypatch.setattr(server, "forward_info_request", forward_info)
    headers = {
        "Authorization": "Bearer test-shared-secret",
        "x-openwebui-user-name": "test-user",
    }

    with TestClient(server.app) as client:
        response = client.get("/api/version", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"path": "api/version"}
