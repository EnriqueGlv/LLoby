import asyncio
import logging
from starlette.requests import ClientDisconnect

from .worker import WStatus


class Orchestrator:

    def __init__(self, workers: list, logger: logging.Logger):

        self.lock = asyncio.Lock()
        self.workers_list = workers
        self.logger = logger
        self.server_stopped = False

        # Initialize workers data structure
        self.workers = {"None" : []}
        for w in self.workers_list:
            self.workers["None"].append(w)


    async def get_worker_for_model(self, model: str, timeout=600):
        """ Returns best worker to forward a request to, depending on model (can be "__any"). 
            Starts one if needed. Blocking. """

        if timeout == 0:
            self.logger.warning(f"orchestrator.get_worker_for_model({model}): timeout exceeded")
            return None

        try:

            # Lock prevents overlapping model requests
            async with self.lock:
                
                # Attempt finding worker based on status and model
                wlist = self.workers_list if model == "__any" else self.workers.get(model, [])
                model_w = self._get_worker_from_list(wlist)

                # w is None if wlist is empty
                if model_w is not None and model_w.status not in [WStatus.DOWN, WStatus.FULL]:
                    
                    # If a worker is UP or BUSY, it can directly handle a request
                    if model_w.status in [WStatus.UP, WStatus.BUSY]:
                        return model_w
                    
                    # Otherwise Status in [STARTING, STOPPING] -> just waits 

                else:

                    # Attempt finding a UP or BUSY worker in workers with "None" model
                    w = self._get_worker_from_list(self.workers["None"])
                    if w is not None and w.status in [WStatus.UP, WStatus.BUSY]:
                        self._update_model(w, model)
                        return w

                    # if no worker is UP or BUSY, fallback on the FULL worker if it exists
                    if model_w is not None and model_w.status == WStatus.FULL:
                        return model_w
                    
                    # If a worker is already starting, waits for it
                    elif w is None or w.status != WStatus.STARTING:

                        # Attempt finding a DOWN worker with "None" model and SLURM state "idle"
                        w = await self._idle_worker(self.workers["None"])

                        # If an idle worker exists, starts it
                        if w is not None:

                            if model != "__any":
                                self._update_model(w, model)
                                
                            # start worker (no wait)
                            asyncio.create_task(w.start_worker(self.update_model_lock))

        except Exception as err:
            self.logger.warning(f"Error in orchestrator.get_worker_for_model({model}): {err}")
            return None

        # When worker is not immediately available, wait for 1s and retry            
        return await self._wait_and_get_worker(model, timeout=timeout-1)


    async def update_model_lock(self, worker, model):
        """ Change worker.model and update self.workers accordingly. Blocking. """

        async with self.lock:
            self._update_model(worker, model) 

    
    def _update_model(self, worker, model):
        """ Change worker.model and update self.workers accordingly """

        self.logger.debug(f"Update model of worker {worker.node}: {worker.model} -> {model}")

        old_model = worker.model
        worker.model = model
        # add worker to its new model entry in 'workers' dict
        self.workers[old_model].remove(worker)
        if model not in self.workers:
            self.workers[model] = []

        self.workers[model].append(worker)
        # if worker.node == "az4-n4090-3":
        #     self.workers[model].insert(0, worker)
        # else:
        #     self.workers[model].append(worker)

        self.logger.debug(f"workers_dict= {self.workers}")


    def _get_worker_from_list(self, workers: list):
        """ Returns worker with best status from a list of workers. Read-only. """

        if len(workers) == 0:
            self.logger.warning("Can't find worker in empty list !")
            return None

        # Attempt selecting best worker only based on its status
        new_worker = workers[0]
        for w in workers:

            # Select new worker by status first and priority then
            if w.status.value > new_worker.status.value: 
                new_worker = w
            
            elif w.status.value == new_worker.status.value:
                
                if w.priority < new_worker.priority:
                    new_worker = w
            
                # equality case
                elif w.priority == new_worker.priority:
                    
                    # When workers are BUSY, handle equality wrt concurrency
                    if new_worker.status == WStatus.BUSY:
                        if w.concurrency < new_worker.concurrency:
                            new_worker = w

                    # When workers are UP handle equality wrt timeout 
                    elif new_worker.status == WStatus.UP:
                        if w.timeout_start < new_worker.timeout_start:
                            new_worker = w

        return new_worker


    async def _wait_and_get_worker(self, model: str, timeout: int):
        await asyncio.sleep(1)
        return await self.get_worker_for_model(model, timeout)


    async def _idle_worker(self, workers: list):

        try:

            proc = await asyncio.create_subprocess_exec(
                "sinfo",
                "-h",          # no header
                "-N",          # node-centric view
                "-o",
                "%N %T",       # nodename and state
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                self.logger.error(f"RuntimeError {stderr.decode()}")

            #TODO: account for VRAM to handle heterogeneous hardware

            # Filter for nodes in 'idle' state
            AVAIL_STATES = ["idle", "idle~"]
            PRIOS = {"idle~": 0, "idle": 1}
            lines = stdout.decode().strip().split("\n")
            avail_nodes = []
            prios_nodes = {}
            for line in lines:
                parts = line.split()
                if len(parts) >= 2 and parts[1] in AVAIL_STATES:
                    avail_nodes.append(parts[0])
                    prios_nodes[parts[0]] = PRIOS[parts[1]]

            # return w if it is available
            best_ws = []
            for w in workers:
                if w.node in avail_nodes:
                    if len(best_ws) == 0 or prios_nodes[best_ws[0].node] == prios_nodes[w.node]:
                        best_ws.append(w)
                    elif prios_nodes[best_ws[0].node] < prios_nodes[w.node]:
                        best_ws = [w]
                   
            if len(best_ws) == 0:
                self.logger.debug(f"No workers available: workers: {[w.node for w in workers]} available nodes: {avail_nodes}")
                return None
            
            return self._get_worker_from_list(best_ws)
            

        except Exception as e:
            self.logger.warning(f"Error in get_worker_for_model: {e}")
            return None

