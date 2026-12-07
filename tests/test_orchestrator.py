"""Tests for ``server.orchestrator``: worker selection and model routing.

The orchestrator is tested with plain ``Worker`` objects (no SLURM involved):
its job is to pick the best worker for a model and, when needed, start an
idle one. ``sinfo`` is faked on the PATH (``fake_slurm`` fixture).
"""

import asyncio
import logging

import pytest

from server.orchestrator import Orchestrator
from server.worker import WStatus


@pytest.fixture
def logger():
    return logging.getLogger("test-orchestrator")


@pytest.fixture
def make_orch(make_worker, logger):
    """Factory building an Orchestrator from a list of workers."""

    def _make(workers):
        return Orchestrator(workers, logger)

    return _make


# ---------------------------------------------------------------------------
# _get_worker_from_list
# ---------------------------------------------------------------------------

class TestGetWorkerFromList:

    def test_empty_list_returns_none(self, make_orch, make_worker):
        orch = make_orch([])
        assert orch._get_worker_from_list([]) is None

    def test_prefers_highest_status(self, make_orch, make_worker):
        """BUSY (5) beats UP (4), which beats FULL (3), etc."""
        w_down = make_worker(node="w-down"); w_down.status = WStatus.DOWN
        w_up = make_worker(node="w-up"); w_up.status = WStatus.UP
        w_busy = make_worker(node="w-busy"); w_busy.status = WStatus.BUSY
        orch = make_orch([w_down, w_up, w_busy])
        assert orch._get_worker_from_list([w_down, w_up, w_busy]) is w_busy

    def test_tie_broken_by_priority(self, make_orch, make_worker):
        """Equal status: the lower ``priority`` number wins."""
        w_hi = make_worker(node="w-hi"); w_hi.status = WStatus.UP; w_hi.priority = 5
        w_lo = make_worker(node="w-lo"); w_lo.status = WStatus.UP; w_lo.priority = 1
        orch = make_orch([w_hi, w_lo])
        assert orch._get_worker_from_list([w_hi, w_lo]) is w_lo

    def test_busy_tie_broken_by_concurrency(self, make_orch, make_worker):
        """Two BUSY workers with equal priority: the least loaded wins."""
        w1 = make_worker(node="w1"); w1.status = WStatus.BUSY; w1.concurrency = 5
        w2 = make_worker(node="w2"); w2.status = WStatus.BUSY; w2.concurrency = 1
        orch = make_orch([w1, w2])
        assert orch._get_worker_from_list([w1, w2]) is w2

    def test_up_tie_broken_by_timeout_start(self, make_orch, make_worker):
        """Two UP workers with equal priority: the one closest to its idle
        timeout (lowest ``timeout_start``) wins, so it is reused before
        expiring."""
        w1 = make_worker(node="w1"); w1.status = WStatus.UP; w1.timeout_start = 100
        w2 = make_worker(node="w2"); w2.status = WStatus.UP; w2.timeout_start = 50
        orch = make_orch([w1, w2])
        assert orch._get_worker_from_list([w1, w2]) is w2


# ---------------------------------------------------------------------------
# _update_model
# ---------------------------------------------------------------------------

class TestUpdateModel:

    def test_move_worker_between_model_buckets(self, make_orch, make_worker):
        """A worker moves from its old model bucket to the new one."""
        w = make_worker(node="w")
        orch = make_orch([w])
        assert w in orch.workers["None"]

        orch._update_model(w, "model-a")
        assert w.model == "model-a"
        assert w not in orch.workers["None"]
        assert w in orch.workers["model-a"]

    def test_move_back_to_none(self, make_orch, make_worker):
        w = make_worker(node="w")
        orch = make_orch([w])
        orch._update_model(w, "model-a")
        orch._update_model(w, "None")
        assert w.model == "None"
        assert w in orch.workers["None"]


# ---------------------------------------------------------------------------
# get_worker_for_model
# ---------------------------------------------------------------------------

class TestGetWorkerForModel:

    @pytest.mark.asyncio
    async def test_returns_up_worker_for_model(self, make_orch, make_worker):
        """A worker already loaded with the requested model is returned."""
        w = make_worker(node="w")
        w.status = WStatus.UP
        orch = make_orch([w])
        orch._update_model(w, "model-a")

        result = await orch.get_worker_for_model("model-a", timeout=1)
        assert result is w

    @pytest.mark.asyncio
    async def test_returns_busy_worker_for_model(self, make_orch, make_worker):
        w = make_worker(node="w")
        w.status = WStatus.BUSY
        orch = make_orch([w])
        orch._update_model(w, "model-a")

        result = await orch.get_worker_for_model("model-a", timeout=1)
        assert result is w

    @pytest.mark.asyncio
    async def test_any_returns_best_worker(self, make_orch, make_worker):
        """``__any`` scans all workers and returns the best one."""
        w1 = make_worker(node="w1"); w1.status = WStatus.DOWN
        w2 = make_worker(node="w2"); w2.status = WStatus.UP
        orch = make_orch([w1, w2])

        result = await orch.get_worker_for_model("__any", timeout=1)
        assert result is w2

    @pytest.mark.asyncio
    async def test_none_worker_reassigned_to_model(self, make_orch, make_worker):
        """An UP worker with model "None" is reassigned to the requested model."""
        w = make_worker(node="w")
        w.status = WStatus.UP
        orch = make_orch([w])

        result = await orch.get_worker_for_model("model-b", timeout=1)
        assert result is w
        assert w.model == "model-b"

    @pytest.mark.asyncio
    async def test_full_worker_returned_as_fallback(self, make_orch, make_worker):
        """If no UP/BUSY worker exists, a FULL worker of the model is returned
        (soft max: it still accepts requests while a new node starts)."""
        w = make_worker(node="w")
        w.status = WStatus.FULL
        orch = make_orch([w])
        orch._update_model(w, "model-a")

        result = await orch.get_worker_for_model("model-a", timeout=1)
        assert result is w

    @pytest.mark.asyncio
    async def test_no_available_worker_returns_none(self, make_orch, make_worker):
        """Only DOWN workers and no idle SLURM node -> None (timeout=0)."""
        w = make_worker(node="w")
        w.status = WStatus.DOWN
        orch = make_orch([w])

        result = await orch.get_worker_for_model("model-a", timeout=0)
        assert result is None

    @pytest.mark.asyncio
    async def test_starts_idle_worker_when_needed(
        self, make_orch, make_worker, fake_slurm, monkeypatch
    ):
        """When no worker is UP, the orchestrator picks an idle SLURM node and
        starts it (as a background task)."""
        from tests.conftest import _FakeBackendHandler, _UnixSocketServer
        import threading

        w = make_worker(node="idle-node")
        w.status = WStatus.DOWN
        orch = make_orch([w])

        # sinfo reports the node as idle
        fake_slurm["set_sinfo_output"]("idle-node idle\n")
        fake_slurm["set_squeue_states"](["RUNNING"])

        # fake backend on the worker's socket so start_worker can complete
        server = _UnixSocketServer(w.socket, _FakeBackendHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

        real_exec = asyncio.create_subprocess_exec

        async def exec_wrapper(*args, **kwargs):
            if args and args[0] == "ssh":
                from tests.test_worker import _FakeTunnelProcess
                return _FakeTunnelProcess()
            return await real_exec(*args, **kwargs)

        try:
            monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_wrapper)
            # timeout=1: one retry after 1s, by which time the worker is UP
            result = await orch.get_worker_for_model("model-x", timeout=2)
        finally:
            server.shutdown()
            server.server_close()

        assert result is w
        assert w.model == "model-x"
        assert w.status == WStatus.UP

    @pytest.mark.asyncio
    async def test_waits_for_starting_worker(self, make_orch, make_worker):
        """A worker in STARTING state is waited for (not replaced)."""
        w = make_worker(node="w")
        w.status = WStatus.STARTING
        orch = make_orch([w])
        orch._update_model(w, "model-a")

        # flip the worker to UP after a short delay, as a real start would
        async def flip():
            await asyncio.sleep(0.05)
            w.status = WStatus.UP

        task = asyncio.create_task(flip())
        result = await orch.get_worker_for_model("model-a", timeout=2)
        await task
        assert result is w

    @pytest.mark.asyncio
    async def test_timeout_zero_returns_none(self, make_orch, make_worker):
        """timeout=0 never waits: if nothing is immediately available, None."""
        w = make_worker(node="w")
        w.status = WStatus.STARTING
        orch = make_orch([w])
        orch._update_model(w, "model-a")

        result = await orch.get_worker_for_model("model-a", timeout=0)
        assert result is None


# ---------------------------------------------------------------------------
# update_model_lock
# ---------------------------------------------------------------------------

class TestUpdateModelLock:

    @pytest.mark.asyncio
    async def test_updates_model_under_lock(self, make_orch, make_worker):
        w = make_worker(node="w")
        orch = make_orch([w])
        await orch.update_model_lock(w, "model-z")
        assert w.model == "model-z"
        assert w in orch.workers["model-z"]
