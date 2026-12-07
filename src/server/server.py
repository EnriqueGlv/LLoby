import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .orchestrator import Orchestrator
from .proxy import forward_request
from .worker import Worker, WStatus
from .routes.ollama import init_ollama_routes
from .routes.openai import init_openai_routes
from .routes.status import init_status_routes
from .utils.logging import init_filtered_logger
from .utils.config import ConfigRoot, SlurmWorkerDetail


class Server:

    def __init__(self, configuration: ConfigRoot):

        # Initialize app state
        self.config           = configuration
        self.ollama_tags      = None
        self.ollama_version   = None
        self.ollama_v1_models = None
        self.active_requests = {}

        # initialize logger
        self.logger = init_filtered_logger(self.config.logging.route_prefix_filter)

        # Initialize workers
        self.workers_list = self.init_workers()

        # Initialize Orchestrator from workers
        self.orchestrator = Orchestrator(self.workers_list, self.logger)

        # Custom startup/shutdown
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            """ Handles clean shutdown. """
            yield

            # close all workers
            self.logger.info("Closing all workers...")
            for w in self.workers_list:
                await w.stop_worker(force=True)
            self.workers_list = {}
            self.logger.info("Workers closed.")

        # Run main app
        self.app = FastAPI(lifespan=lifespan)

        # Initialize routes
        ROUTES_KIND = self.config.application.routes_kind
        if ROUTES_KIND == "ollama":
            init_ollama_routes(self)
        elif ROUTES_KIND == "openai":
            init_openai_routes(self)
        init_status_routes(self)


    def init_workers(self):
        """ Initialize workers objects from configuration and return them in a list. """
        workers_list = []

        for group_name, group_config in self.config.slurm_workers.items():

            # override default config with group config
            resolved_dict = self.config.slurm_defaults.model_dump()
            overrides = {k: v for k, v in group_config.model_dump().items() if v is not None}
            resolved_dict.update(overrides)
            worker_config = SlurmWorkerDetail(**resolved_dict)

            # create workers with their config
            for wnode in group_config.workers:
                w = Worker(wnode, worker_config, self.logger)
                workers_list.append(w)
                self.logger.debug(f"Created worker {wnode} with config {worker_config}")

            self.logger.info(f"Successfully loaded group of workers: {group_name}")

        return workers_list


    async def forward_info_request(self, path: str, request: Request):
        """ Forwards a non-LLM request: version, ps, tags, models... """
        
        worker = await self.orchestrator.get_worker_for_model("__any")

        if worker is None:
            self.logger.error(f"Can't find worker for request {path} (maybe because resources are busy)")
            return JSONResponse(status_code=503, content={"error": "No worker available for this request"})

        try:
            result = await forward_request(path, request, worker, False, self.logger)
            return result
        except Exception as e:
            self.logger.exception(f"Error forwarding info request: {e}")
            return JSONResponse(status_code=500, content={"error": "Internal error while forwarding request"})

    
    async def forward_llm_request(self, path: str, request: Request, model: str):
        """ Forwards a LLM request: finds appropriate worker for model and forwards. Resets model timeout. """

        worker = await self.orchestrator.get_worker_for_model(model)

        if worker is None:
            self.logger.error(f"Can't find worker for model {model} (maybe because resources are busy)")
            return JSONResponse(status_code=503, content={"error": f"No worker available for model {model}"})

        # increase concurrency and start worker if current worker is FULL
        await worker.incr_concurrency(self.orchestrator)

        request_id = str(uuid.uuid4())
        self.active_requests[request_id] = {
            "worker": worker.node,
            "user": getattr(request.state, "authenticated_username", None) or "unknown",
            "path": request.url.path,
            "started_at": time.monotonic(),
        }

        def finish_request():
            self.active_requests.pop(request_id, None)

        # forward request to worker
        try:
            result = await forward_request(
                path,
                request,
                worker,
                True,
                self.logger,
                on_complete=finish_request,
            )
            return result
        except Exception as e:
            finish_request()
            self.logger.exception(f"Error forwarding LLM request: {e}")
            return JSONResponse(status_code=500, content={"error": "Internal error while forwarding request"})

