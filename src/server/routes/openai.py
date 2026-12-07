import json
from fastapi import Request
from fastapi.responses import JSONResponse

from ..proxy import forward_request
from ..worker import WStatus
from ..utils.auth import authenticate_request, authentication_error


def extract_model_from_v1_models(v1_models, model: str):
    if v1_models != None:
        json_models = json.loads(v1_models.body)
        if "data" in json_models:
            models = json_models["data"]
            for m in models:
                if m["id"] == model:
                    return m
    return None


def auth_user():
    pass


def require_authentication(server, request):
    return authenticate_request(request, server.config.security, server.logger)


def init_openai_routes(server):
    """ Init routes supported by openai-compatible apps. """

    @server.app.get("/v1/models")
    async def v1_models(request: Request):
        auth = await require_authentication(server, request)
        if not auth.authenticated:
            return authentication_error(auth)

        # models can't change until LLoby restarts
        if server.ollama_v1_models != None:
            return server.ollama_v1_models
        
        result = await server.forward_info_request("v1/models", request)
        
        # don't save bad responses
        if 200 <= result.status_code < 300:
            server.ollama_v1_models = result
        
        return result

    @server.app.get("/v1/models/{model}")
    async def v1_models_model(model: str, request: Request):
        auth = await require_authentication(server, request)
        if not auth.authenticated:
            return authentication_error(auth)

        # Attempt retrieving model info from stored /v1/models
        m_info = extract_model_from_v1_models(server.ollama_v1_models, model)
        if m_info is not None:
            return m_info

        # Fallback
        result = await server.forward_info_request(f"v1/models/{model}", request)
        return result

    @server.app.api_route(
        "/{path:path}",
        methods=["POST"],
    )
    async def api_post(path: str, request: Request):
        """Forward requests to ollama"""

        auth = await require_authentication(server, request)
        if not auth.authenticated:
            server.logger.warning(f"Authentication failure, REQ={path}")
            return authentication_error(auth)

        request.state.authenticated_username = auth.username
        if auth.username:
            server.logger.info(f"Authenticated username: {auth.username}, REQ={path}")

        allowed_routes = [  # support open-ai routes exposed by llama.cpp
            "v1/chat/completions",
            "v1/completions",
            "v1/embeddings",
        ]

        if path not in allowed_routes:
            return JSONResponse(
                status_code=405,
                content={"error": "Unsupported route"},
            )

        req_json = await request.json()

        if "model" not in req_json:
            err_str = f"No model given for request POST /{path}"
            server.logger.error(err_str)
            return JSONResponse(
                status_code=400,
                content={"error": err_str, "code": "INVALID_INPUT"},
            )

        # extract model from request
        model = req_json["model"]

        # Check if model is available in llama.cpp
        m_info = extract_model_from_v1_models(server.ollama_v1_models, model)

        if m_info is None:
            err_str = f"llama.cpp model not found: {model} (POST /{path}) ; list models: GET /v1/models"
            server.logger.error(err_str)
            return JSONResponse(
                status_code=400,
                content={"error": err_str, "code": "INVALID_INPUT"},
            )

        # forward request
        result = await server.forward_llm_request(path, request, model)

        return result
