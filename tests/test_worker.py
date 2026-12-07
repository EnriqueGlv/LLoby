"""Tests for ``server.worker``: Worker lifecycle, concurrency and SLURM jobs.

SLURM is faked on the PATH (see the ``fake_slurm`` fixture in ``conftest.py``),
so no cluster is needed. The ssh tunnel is replaced by a fake process.
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from server.worker import WStatus


# ---------------------------------------------------------------------------
# WStatus
# ---------------------------------------------------------------------------

class TestWStatus:

    def test_priority_ordering(self):
        """Statuses are ordered by priority: DOWN < STOPPING < STARTING <
        FULL < UP < BUSY (higher value = more useful for a new request)."""
        assert WStatus.DOWN.value < WStatus.STOPPING.value
        assert WStatus.STOPPING.value < WStatus.STARTING.value
        assert WStatus.STARTING.value < WStatus.FULL.value
        assert WStatus.FULL.value < WStatus.UP.value
        assert WStatus.UP.value < WStatus.BUSY.value


# ---------------------------------------------------------------------------
# Concurrency management
# ---------------------------------------------------------------------------

class TestConcurrency:

    def test_decrement_at_zero_does_not_make_worker_up(self, make_worker):
        worker = make_worker()
        worker.decr_concurrency()

        assert worker.concurrency == 0
        assert worker.status == WStatus.DOWN
        assert worker.timeout_task is None

    def test_decrement_during_shutdown_preserves_worker_status(self, make_worker):
        worker = make_worker()
        worker.status = WStatus.STOPPING
        worker.concurrency = 1
        worker.decr_concurrency()

        assert worker.concurrency == 0
        assert worker.status == WStatus.STOPPING
        assert worker.timeout_task is None

    def test_decrement_keeps_full_status_at_concurrency_limit(self, make_worker):
        worker = make_worker(max_requests=2)
        worker.status = WStatus.FULL
        worker.concurrency = 3
        worker.decr_concurrency()

        assert worker.concurrency == 2
        assert worker.status == WStatus.FULL

    def test_ssh_host_key_checking_defaults_to_strict(self, make_worker):
        worker = make_worker()
        args = worker._ssh_tunnel_args()

        assert args[0:2] == ["ssh", "-N"]
        assert "StrictHostKeyChecking=yes" in args
        assert "StrictHostKeyChecking=no" not in args
        assert "UserKnownHostsFile=/dev/null" not in args

    def test_ssh_host_key_checking_can_be_disabled_explicitly(self, make_worker):
        worker = make_worker(ssh_strict_host_key_checking=False)

        assert "StrictHostKeyChecking=no" in worker._ssh_tunnel_args()
        assert "UserKnownHostsFile=/dev/null" in worker._ssh_tunnel_args()

    @pytest.mark.asyncio
    async def test_incr_up_to_busy(self, make_worker):
        """A UP worker becomes BUSY when it receives a request."""
        w = make_worker(max_requests=2)
        w.status = WStatus.UP
        await w.incr_concurrency(orchestrator=None)
        assert w.concurrency == 1
        assert w.status == WStatus.BUSY

    @pytest.mark.asyncio
    async def test_incr_up_to_full(self, make_worker):
        """A worker reaches FULL when concurrency == max_requests."""
        w = make_worker(max_requests=2)
        w.status = WStatus.UP
        await w.incr_concurrency(orchestrator=None)
        orchestrator = SimpleNamespace(
            workers={"None": []},
            _get_worker_from_list=lambda workers: SimpleNamespace(status=WStatus.UP)
        )
        await w.incr_concurrency(orchestrator=orchestrator)
        assert w.concurrency == 2
        assert w.status == WStatus.FULL

    @pytest.mark.asyncio
    async def test_decr_full_to_busy(self, make_worker):
        """When a request finishes on a FULL worker, it becomes BUSY."""
        w = make_worker(max_requests=2)
        w.status = WStatus.FULL
        w.concurrency = 2
        w.decr_concurrency()
        assert w.concurrency == 1
        assert w.status == WStatus.BUSY

    @pytest.mark.asyncio
    async def test_decr_busy_to_up_starts_timeout(self, make_worker):
        """When the last request finishes, the worker goes back to UP and its
        idle timeout task is started."""
        w = make_worker(max_requests=2, timeout=1)
        w.status = WStatus.BUSY
        w.concurrency = 1
        w.decr_concurrency()
        assert w.concurrency == 0
        assert w.status == WStatus.UP
        assert w.timeout_task is not None
        assert w.timeout_task.cancelled() is False

    @pytest.mark.asyncio
    async def test_incr_cancels_timeout(self, make_worker):
        """A new request cancels the pending idle timeout."""
        w = make_worker(max_requests=2, timeout=1)
        w.status = WStatus.UP
        w.start_timeout()
        task = w.timeout_task
        await w.incr_concurrency(orchestrator=None)
        assert w.timeout_task is None
        # give the loop a chance to process the cancellation
        await asyncio.sleep(0)
        assert task.cancelled() is True


# ---------------------------------------------------------------------------
# start_worker (SLURM job submission)
# ---------------------------------------------------------------------------

class TestStartWorker:

    @pytest.mark.asyncio
    async def test_start_submits_job_and_reaches_up(
        self, make_worker, fake_slurm, monkeypatch
    ):
        """A DOWN worker is submitted via sbatch, waits for RUNNING, then is
        marked UP once the backend answers on its socket."""
        from tests.conftest import _FakeBackendHandler, _UnixSocketServer

        w = make_worker()
        fake_slurm["set_squeue_states"](["PENDING", "RUNNING"])

        # the worker's "backend" is a fake server on the worker's UNIX socket
        server = _UnixSocketServer(w.socket, _FakeBackendHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # only intercept the ssh tunnel; sbatch/squeue use the fake PATH
            real_exec = asyncio.create_subprocess_exec

            async def exec_wrapper(*args, **kwargs):
                if args and args[0] == "ssh":
                    return _FakeTunnelProcess()
                return await real_exec(*args, **kwargs)

            monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_wrapper)
            await w.start_worker(update_model_callback=None)
        finally:
            server.shutdown()
            server.server_close()

        assert w.status == WStatus.UP
        assert w.jobid == 42  # parsed from "Submitted batch job 42"
        assert w.timeout_task is not None

    @pytest.mark.asyncio
    async def test_start_fails_on_sbatch_error(self, make_worker, monkeypatch):
        """If sbatch fails, the worker goes back to DOWN."""
        w = make_worker()

        async def failing_exec(*args, **kwargs):
            return _FakeProcess(returncode=1, stdout=b"", stderr=b"sbatch: error")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", failing_exec)
        await w.start_worker(update_model_callback=None)
        assert w.status == WStatus.DOWN
        assert w.jobid is None

    @pytest.mark.asyncio
    async def test_start_fails_on_unparseable_sbatch_output(self, make_worker, monkeypatch):
        """If sbatch output can't be parsed, the worker goes back to DOWN."""
        w = make_worker()

        async def weird_exec(*args, **kwargs):
            return _FakeProcess(returncode=0, stdout=b"weird output", stderr=b"")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", weird_exec)
        await w.start_worker(update_model_callback=None)
        assert w.status == WStatus.DOWN

    @pytest.mark.asyncio
    async def test_start_noop_when_already_running(self, make_worker):
        """Starting an already UP worker is a no-op."""
        w = make_worker()
        w.status = WStatus.UP
        await w.start_worker(update_model_callback=None)
        assert w.status == WStatus.UP
        assert w.jobid is None


# ---------------------------------------------------------------------------
# wait_until_running
# ---------------------------------------------------------------------------

class TestWaitUntilRunning:

    @pytest.mark.asyncio
    async def test_reaches_running(self, make_worker, fake_slurm):
        w = make_worker()
        w.jobid = 42
        fake_slurm["set_squeue_states"](["PENDING", "PENDING", "RUNNING"])
        assert await w.wait_until_running(poll_interval=0.01) is True

    @pytest.mark.asyncio
    async def test_job_failed_before_running(self, make_worker, fake_slurm):
        w = make_worker()
        w.jobid = 42
        fake_slurm["set_squeue_states"](["FAILED"])
        assert await w.wait_until_running(poll_interval=0.01) is False

    @pytest.mark.asyncio
    async def test_timeout_after_max_attempts(self, make_worker, fake_slurm):
        w = make_worker()
        w.jobid = 42
        fake_slurm["set_squeue_states"](["PENDING", "PENDING", "PENDING"])
        assert await w.wait_until_running(poll_interval=0.01, max_attempts=2) is False


# ---------------------------------------------------------------------------
# stop_worker
# ---------------------------------------------------------------------------

class TestStopWorker:

    @pytest.mark.asyncio
    async def test_stop_running_worker(self, make_worker, fake_slurm):
        """Stopping an UP worker cancels its SLURM job and resets its state."""
        w = make_worker()
        w.status = WStatus.UP
        w.jobid = 42

        calls = []

        async def update_cb(worker, model):
            calls.append((worker.node, model))

        w.update_model_callback = update_cb
        await w.stop_worker()

        assert w.status == WStatus.DOWN
        assert w.jobid is None
        assert calls == [("fake-node", "None")]
        assert "42" in fake_slurm["scancel_calls"].read_text()

    @pytest.mark.asyncio
    async def test_stop_down_worker_ignored(self, make_worker):
        """Stopping a DOWN worker (without force) is ignored."""
        w = make_worker()
        w.status = WStatus.DOWN
        await w.stop_worker()
        assert w.status == WStatus.DOWN

    @pytest.mark.asyncio
    async def test_stop_busy_worker_ignored(self, make_worker):
        """Stopping a BUSY worker (without force) is ignored."""
        w = make_worker()
        w.status = WStatus.BUSY
        await w.stop_worker()
        assert w.status == WStatus.BUSY


# ---------------------------------------------------------------------------
# Idle timeout
# ---------------------------------------------------------------------------

class TestWorkerTimeout:

    @pytest.mark.asyncio
    async def test_timeout_stops_worker(self, make_worker):
        """After ``timeout`` minutes of inactivity the worker stops itself."""
        w = make_worker(timeout=0)  # 0 minutes -> immediate
        w.status = WStatus.UP
        w.update_model_callback = None
        w.start_timeout()
        # wait for the timeout task to run
        for _ in range(100):
            await asyncio.sleep(0.01)
            if w.status == WStatus.DOWN:
                break
        assert w.status == WStatus.DOWN
        assert w.timeout_start == -1

    @pytest.mark.asyncio
    async def test_timeout_cancellation_is_clean(self, make_worker):
        """Cancelling the timeout task leaves the worker untouched."""
        w = make_worker(timeout=1)
        w.status = WStatus.UP
        w.start_timeout()
        w.timeout_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w.timeout_task
        assert w.status == WStatus.UP
        assert w.timeout_start == -1


# ---------------------------------------------------------------------------
# Helpers: fake subprocesses
# ---------------------------------------------------------------------------

class _FakeProcess:
    """Minimal stand-in for asyncio.subprocess.Process."""

    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr

    async def communicate(self, input=None):
        return self._stdout, self._stderr


class _FakeTunnelProcess:
    """Stand-in for the ssh tunnel process."""

    returncode = None

    def terminate(self):
        self.returncode = -15
