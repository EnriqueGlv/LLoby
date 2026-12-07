import asyncio
import httpx
import logging
import os
import re
from datetime import datetime
from enum import Enum

from .utils.config import SlurmWorkerDetail


class WStatus(Enum):
    """ Status of the nodes, ordered by priority when asked to run a job. """
    
    DOWN     = 0 # Dangerous: only state where other jobs may be running on the node 
    STOPPING = 1
    STARTING = 2
    FULL     = 3
    UP       = 4
    BUSY     = 5 


class Worker:

    def __init__(self, node: str, config: SlurmWorkerDetail, logger: logging.Logger):
        
        # Static data
        self.node     = node
        self.part     = config.partition
        self.cmds     = config.commands
        self.job_name = config.job_name
        self.out_dir  = config.out_dir
        self.sock_dir = config.socket_dir
        self.port     = config.port
        self.timeout  = config.timeout
        self.logger   = logger
        self.priority = config.priority
        self.max_requests = config.max_requests 
        self.ssh_strict_host_key_checking = (
            config.ssh_strict_host_key_checking
            if config.ssh_strict_host_key_checking is not None
            else True
        )

        # Dynamic data
        self.status   = WStatus.DOWN
        self.model    = "None"
        self.jobid    = None
        self.timeout_start = -1
        
        # create output dir for slurm if needed
        if not os.path.isdir(self.out_dir):
            os.makedirs(self.out_dir)

        # Initialize worker's concurrency
        self.concurrency = 0
        
        # initialize timeout
        self.timeout_task = None
        
        # initialize ssh tunnel process
        if not os.path.isdir(self.sock_dir):
            os.makedirs(self.sock_dir)
        self.tunnel_process = None
        self.socket = f"{self.sock_dir}/{self.node}.sock"

        # HTTP client targeting worker's UNIX socket (reused across requests)
        self.client: httpx.AsyncClient | None = None


    def get_client(self) -> httpx.AsyncClient:
        """ Returns an existing active httpx.AsyncClient for this worker's UNIX socket or creates one. """
        if self.client is None or self.client.is_closed:
            transport = httpx.AsyncHTTPTransport(uds=self.socket)
            self.client = httpx.AsyncClient(transport=transport, timeout=None)
        return self.client


    async def close_client(self):
        """ Closes the worker's httpx.AsyncClient if open. """
        if self.client is not None:
            if not self.client.is_closed:
                await self.client.aclose()
            self.client = None


    def _ssh_tunnel_args(self) -> list[str]:
        args = ["ssh", "-N"]
        if self.ssh_strict_host_key_checking:
            args.extend(["-o", "StrictHostKeyChecking=yes"])
        else:
            args.extend(
                ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]
            )
        args.extend(
            ["-L", f"{self.socket}:localhost:{self.port}", f"{self.node}.dalek"]
        )
        return args

    
    def decr_concurrency(self):
        if self.concurrency <= 0:
            self.concurrency = 0
            self.logger.warning(f"Ignoring concurrency decrement for idle worker {self.node}")
            return

        self.concurrency -= 1

        if self.status in [WStatus.DOWN, WStatus.STOPPING, WStatus.STARTING]:
            return

        if self.concurrency == 0:
            self.start_timeout()
            self.status = WStatus.UP

        elif self.concurrency >= self.max_requests:
            self.status = WStatus.FULL

        else:
            self.status = WStatus.BUSY

    async def incr_concurrency(self, orchestrator):
        self.concurrency += 1

        if self.timeout_task is not None:
            self.timeout_task.cancel()
            self.timeout_task = None
        
        if self.concurrency < self.max_requests:
            self.status = WStatus.BUSY

        elif self.concurrency == self.max_requests:
            self.status = WStatus.FULL

            # when a worker is full, start another with None model
            # (do it only if no None worker is already UP or BUSY)
            w = orchestrator._get_worker_from_list(orchestrator.workers["None"])
            if w is None or w.status not in [WStatus.STARTING, WStatus.UP, WStatus.BUSY]:
                next_worker = await orchestrator._idle_worker(orchestrator.workers["None"])
                if next_worker is None:
                    self.logger.error(f"Can't find available worker (maybe because resources are busy)")
                else:
                    asyncio.create_task(next_worker.start_worker(orchestrator.update_model_lock))

    async def start_worker(self, update_model_callback):
        """ Assign worker to a model and starts slurm job if needed. """

        self.logger.debug(f"start worker {self.node} with status {self.status} and model {self.model} and jobid {self.jobid}")

        self.update_model_callback = update_model_callback

        # if worker is already running/starting, no need to start it
        if self.status in [WStatus.STARTING, WStatus.UP, WStatus.BUSY]:
            self.logger.debug(f"Worker {self.node} already started or starting: no need to start it.")
            return

        # if worker is DOWN or STOPPING, starts node with ollama
        if self.status in [WStatus.DOWN, WStatus.STOPPING]:

            self.status = WStatus.STARTING

            PART     = self.part
            WORKER   = self.node
            JOB_NAME = self.job_name
            OUTDIR   = self.out_dir
            CMDS     = "\n".join(self.cmds)

            # create slurm job
            #TODO: configurable timeout
            JOB = \
f"""#!/bin/bash
#SBATCH -p {PART}
#SBATCH -w {WORKER}
#SBATCH -J {JOB_NAME}
#SBATCH -o {OUTDIR}/{WORKER}_latest.out
#SBATCH --exclusive

{CMDS}
"""
            
            # submit sbatch script
            proc = await asyncio.create_subprocess_exec(
                "sbatch",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate(JOB.encode())

            if proc.returncode != 0:
                self.logger.error(f"RuntimeError {stderr.decode()}")
                self.status = WStatus.DOWN
                return

            # Parse job id: example "Submitted batch job 123456"
            match = re.search(r"Submitted batch job (\d+)", stdout.decode())
            if not match:
                self.logger.error(f"RuntimeError: Could not parse sbatch output: {stdout.decode()}")
                self.status = WStatus.DOWN
                return

            self.jobid = int(match.group(1))
            self.logger.debug(stdout.decode().strip())

            # waits for slurm alloc
            if not await self.wait_until_running():
                self.logger.error(f"Failed to allocate slurm node {self.node}")
                # TODO: stoppe le worker si le noeud s'alloue pas
                await self.stop_worker()
                return

            # Open SSH tunnel
            self.tunnel_process = await asyncio.create_subprocess_exec(
                *self._ssh_tunnel_args()
            )
            
            # waits for ollama server to be ready
            if not await self.wait_for_openai_ready(self.port):
                self.logger.error(f"Failed to start backend server on {self.node}")
                # self.status = WStatus.DOWN
                # TODO: stoppe le worker si le serveur démarre pas
                await self.stop_worker()
                return
            
            # Worker is up when Ollama is ready
            self.status = WStatus.UP

            # Initialize timeout
            self.start_timeout()
            

    async def wait_until_running(self, poll_interval: float = 1.0, max_attempts: int = 300):
        """ Waits for slurm job to be in RUNNING state. """

        attempt = 0
        while attempt < max_attempts:

            attempt += 1

            proc = await asyncio.create_subprocess_exec(
                "squeue",
                "-j",
                str(self.jobid),
                "-h",          # no header
                "-o",
                "%T",          # state only
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                self.logger.error(f"RuntimeError {stderr.decode()}")

            state = stdout.decode().strip()

            if state == "RUNNING":
                self.logger.debug(f"Worker {self.node} successfully started. Job id: {self.jobid}")
                return True

            if state in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"}:
                self.logger.error(f"RuntimeError: Job ended before reaching RUNNING: {state}")
                return False

            await asyncio.sleep(poll_interval)
        
        return False


    async def wait_for_openai_ready(self, port: int, poll_interval: float = 1.0, max_attempts: int = 120):
        """ Waits for backend inference server to be ready by checking health endpoint. """
        
        attempt = 0
        while attempt < max_attempts:
            try:
                client = self.get_client()
                response = await client.get(f"http://localhost:{port}/v1/models", timeout=5.0)
                if response.status_code == 200:
                    self.logger.debug(f"Backend server on {self.node}:{port} is ready")
                    return True
            except (httpx.ConnectError, httpx.RequestError, asyncio.TimeoutError):
                # Server not ready yet
                pass
            
            attempt += 1
            await asyncio.sleep(poll_interval)
        
        self.logger.error(f"Timeout waiting for Backend server on {self.node}:{port} to be ready")
        return False


    async def stop_worker(self, force=False):
        """ Cancel slurm job for a running worker. """

        if self.status not in [WStatus.UP, WStatus.STARTING]:
            if not force or self.status == WStatus.DOWN:
                self.logger.warning(f"Trying to stop a worker with status {self.status}: ignored")
                return
        
        self.status = WStatus.STOPPING

        self.logger.debug(f"Stopping job {self.jobid}")

        # Close HTTP client before terminating tunnel and deleting socket
        await self.close_client()

        # Stop tunnel
        if self.tunnel_process is not None:
            if self.tunnel_process.returncode is None:
                self.tunnel_process.terminate()
            self.tunnel_process = None
            if os.path.exists(self.socket):
                os.remove(self.socket)

        # Only cancel the job if we have a valid job ID
        if self.jobid is not None:
            # cancel sbatch job
            proc = await asyncio.create_subprocess_exec(
                "scancel",
                str(self.jobid),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                self.logger.error(f"RuntimeError {stderr.decode()}")

        # Update worker state
        self.jobid  = None
        self.status = WStatus.DOWN

        # Update worker model using callback
        if self.update_model_callback is not None:
            await self.update_model_callback(self, "None")

        self.logger.debug(f"Worker {self.node} stopped !")


    async def worker_timeout(self):
        """ Stops worker job after self.timeout minutes. Cancel-safe. """
        
        try:
            self.logger.debug(f"Worker {self.node} waiting for {self.timeout} minutes to close.")
            self.timeout_start = datetime.now()
            await asyncio.sleep(self.timeout * 60)
            self.timeout_start = -1
            await self.stop_worker()

        except asyncio.CancelledError:
            self.timeout_start = -1
            self.logger.debug(f"Timeout canceled for worker {self.node}.")
            raise


    def start_timeout(self):
        """ Starts timeout to stop worker's job. """

        self.timeout_task = asyncio.create_task(self.worker_timeout())


