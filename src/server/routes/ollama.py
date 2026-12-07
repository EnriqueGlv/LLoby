import json
from fastapi import Request
from fastapi.responses import JSONResponse

from ..proxy import forward_request
from ..utils.auth import authenticate_request, authentication_error
from ..worker import WStatus


async def require_authentication(server, request):
    auth = await authenticate_request(request, server.config.security, server.logger)
    if not auth.authenticated:
        server.logger.warning("Ollama authentication failure, REQ=%s", request.url.path)
        return authentication_error(auth)
    request.state.authenticated_username = auth.username
    return None


def init_ollama_routes(server):
    """ Init routes supported by ollama. """

    @server.app.get("/api/version")
    async def api_version(request: Request):
        auth_error = await require_authentication(server, request)
        if auth_error:
            return auth_error
        
        # if version isn't stored, start a dummy worker to process it
        if server.ollama_version != None:
            return server.ollama_version
        else:
            result = await server.forward_info_request("api/version", request)
            server.ollama_version = result
            return result


    @server.app.get("/api/tags")
    async def api_tags(request: Request):
        auth_error = await require_authentication(server, request)
        if auth_error:
            return auth_error
        
        # if version isn't stored, start a dummy worker to process it
        if server.ollama_tags != None:
            return server.ollama_tags
        else:
            result = await server.forward_info_request("api/tags", request)
            server.ollama_tags = result
            return result


    @server.app.get("/v1/models")
    async def v1_models(request: Request):
        auth_error = await require_authentication(server, request)
        if auth_error:
            return auth_error

        # if version isn't stored, start a dummy worker to process it
        if server.ollama_v1_models != None: # TODO: return cached value only if no worker is UP
            return server.ollama_v1_models
        else:
            result = await server.forward_info_request("v1/models", request)
            server.ollama_v1_models = result
            return result


    # TODO: store models information server-side ?
    @server.app.get("/v1/models/{model}")
    async def v1_models_model(model: str, request: Request):
        auth_error = await require_authentication(server, request)
        if auth_error:
            return auth_error
        result = await server.forward_info_request(f"v1/models/{model}", request)
        return result


    @server.app.get("/api/ps")
    async def api_ps(request: Request):
        """Gather /api/ps for all running or busy workers."""
        auth_error = await require_authentication(server, request)
        if auth_error:
            return auth_error

        ollama_ps = {"models": []}

        for worker in server.workers_list:

            if worker.model != "None" and worker.status in [WStatus.UP, WStatus.BUSY]:
                result = await forward_request("api/ps", request, worker, False, server.logger)
                w_ps = json.loads(result.body)
                if "models" in w_ps and type(w_ps["models"]) == list:
                    ollama_ps["models"].extend(w_ps["models"])

        return ollama_ps
        
        
    @server.app.api_route(
        "/{path:path}",
        methods=["POST"],
    )
    async def api_post(path: str, request: Request):
        """Forward requests to ollama"""
        auth_error = await require_authentication(server, request)
        if auth_error:
            return auth_error
        
        # TODO: allow all methods for admin users ?
        allowed_routes = [  # ollama routes
                            "api/generate",
                            "api/chat",
                            "api/embed",
                            "api/show",
                            # support open-ai routes exposed by ollama (beta)
                            "v1/chat/completions",
                            "v1/completions",
                            "v1/embeddings"
                            ]
        
        if path in allowed_routes:
            
            # api/show doesn't need model to be loaded by worker
            if path == "api/show":

                result = await server.forward_info_request(path, request)                

            else:

                req_json = await request.json()

                if "model" not in req_json:
                    server.logger.error(f"No model given for request POST /{path}")
                    return JSONResponse(
                            status_code=400,
                            content={"error": "model not found", "code": "INVALID_INPUT"}
                        )

                # extract model from request
                model = req_json["model"]

                # forward request
                result = await server.forward_llm_request(path, request, model)

            return result

        return JSONResponse(
            status_code=405,
            content={"error": "Unsupported route"},
        )
