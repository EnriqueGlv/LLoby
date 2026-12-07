"""Shared fixtures for the LLoby test suite.

The package is installed in editable mode (``uv sync``), so ``import server``
works from anywhere. Fixtures here keep the tests hermetic:

* no SLURM cluster is required (``sbatch``/``squeue``/``sinfo``/``scancel`` are
  faked on the PATH),
* no real inference backend is required (a fake upstream HTTP server is served
  over a UNIX socket, exactly like the real workers),
* no network access is required.
"""

import asyncio
import json
import logging
import os
import socketserver
import threading
from http.server import BaseHTTPRequestHandler

import httpx
import pytest


# ---------------------------------------------------------------------------
# Fake upstream inference server (served over a UNIX socket)
# ---------------------------------------------------------------------------

class _FakeBackendHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible backend used to test the proxy layer.

    It mimics the behaviour of the real llama.cpp / ollama backends:
    * ``GET  /v1/models``            -> JSON list of models
    * ``GET  /api/version``          -> JSON version
    * ``POST /v1/chat/completions``  -> JSON or NDJSON stream depending on
      the ``"stream"`` field of the request body
    * ``POST /echo``                 -> echoes the request (method, path,
      headers, body) as JSON, used to assert header filtering
    * ``POST /slow``                 -> sleeps before answering (timeout tests)
    """

    def log_message(self, *args):  # silence default access log
        pass

    def _send_json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send_json({
                "object": "list",
                "data": [
                    {"id": "fake-model-1", "object": "model"},
                    {"id": "fake-model-2", "object": "model"},
                ],
            })
        elif self.path.startswith("/api/version"):
            self._send_json({"version": "0.0.0-fake"})
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self):
        body = self._read_body()
        if self.path.startswith("/echo"):
            self._send_json({
                "method": self.command,
                "path": self.path,
                "headers": {k: v for k, v in self.headers.items()},
                "body": body.decode(errors="replace"),
            })
        elif self.path.startswith("/slow"):
            import time
            time.sleep(2)
            self._send_json({"ok": True})
        elif self.path.startswith("/v1/chat/completions"):
            try:
                req = json.loads(body or b"{}")
            except json.JSONDecodeError:
                req = {}
            if req.get("stream"):
                # NDJSON stream: 3 chunks + [DONE]
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for i in range(3):
                    chunk = {
                        "object": "chat.completion.chunk",
                        "choices": [{"delta": {"content": f"tok{i}"}}],
                    }
                    self.wfile.write((json.dumps(chunk) + "\n").encode())
                    self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n')
            else:
                self._send_json({
                    "object": "chat.completion",
                    "choices": [{"message": {"role": "assistant", "content": "hello from fake backend"}}],
                })
        else:
            self._send_json({"error": "not found"}, status=404)


class _UnixSocketServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


@pytest.fixture
def fake_backend(tmp_path):
    """Start a fake inference backend on a UNIX socket.

    Yields a dict with:
    * ``socket``: path of the UNIX socket
    * ``port``:   the port the socket stands in for (used to build the
      ``http://localhost:<port>`` URLs that httpx rewrites through the UDS)
    """
    sock_path = str(tmp_path / "backend.sock")
    server = _UnixSocketServer(sock_path, _FakeBackendHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield {"socket": sock_path, "port": 8080}
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Worker factory (no SLURM, no real socket)
# ---------------------------------------------------------------------------

@pytest.fixture
def make_worker(tmp_path):
    """Factory returning a ``Worker`` that never touches SLURM.

    The worker's ``out_dir``/``socket_dir`` are created under ``tmp_path``.
    """
    from server.utils.config import SlurmWorkerDetail
    from server.worker import Worker

    created = []

    def _make(node="fake-node", max_requests=2, timeout=1, **overrides):
        cfg = SlurmWorkerDetail(
            workers=[node],
            commands=["echo hello"],
            job_name="test-job",
            port=8080,
            partition="test",
            out_dir=str(tmp_path / "slurm_out"),
            socket_dir=str(tmp_path / "sockets"),
            timeout=timeout,
            max_requests=max_requests,
            priority=0,
            **overrides,
        )
        w = Worker(node, cfg, logger=logging.getLogger("test-worker"))
        created.append(w)
        return w

    yield _make

    # cleanup: cancel pending timeout tasks and close clients
    async def _cleanup():
        for w in created:
            if w.timeout_task is not None:
                w.timeout_task.cancel()
            await w.close_client()

    try:
        asyncio.get_running_loop().create_task(_cleanup())
    except RuntimeError:
        asyncio.run(_cleanup())


@pytest.fixture
def worker_with_backend(make_worker, fake_backend):
    """A worker whose httpx client talks to the fake backend over UDS."""
    w = make_worker()
    w.client = httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=fake_backend["socket"]),
        timeout=None,
    )
    return w


# ---------------------------------------------------------------------------
# Fake SLURM environment
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_slurm(tmp_path, monkeypatch):
    """Fake the SLURM CLI tools (sbatch, squeue, sinfo, scancel) on PATH.

    The behaviour can be tuned through the returned dict:

    * ``set_squeue_states(states)`` : states returned by successive ``squeue``
      calls (default: a single "RUNNING")
    * ``set_sinfo_output(output)``  : stdout of ``sinfo -h -N -o "%N %T"``
    * ``scancel_calls``             : file recording the args of ``scancel``
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    sbatch = bin_dir / "sbatch"
    sbatch.write_text(
        "#!/bin/bash\ncat > /dev/null\necho 'Submitted batch job 42'\n"
    )
    squeue = bin_dir / "squeue"
    squeue.write_text(
        f"""#!/bin/bash
STATE_FILE="{state_dir}/squeue_state"
if [ -f "$STATE_FILE" ]; then
    n=$(cat "$STATE_FILE")
    state=$(sed -n "$((n+1))p" "{state_dir}/squeue_states")
    echo $((n+1)) > "$STATE_FILE"
    echo "$state"
else
    echo "RUNNING"
fi
"""
    )
    sinfo = bin_dir / "sinfo"
    sinfo.write_text(
        f"""#!/bin/bash
cat "{state_dir}/sinfo_output" 2>/dev/null || echo ""
"""
    )
    scancel = bin_dir / "scancel"
    scancel.write_text(
        f"""#!/bin/bash
echo "$@" >> "{state_dir}/scancel_calls"
"""
    )
    for tool in (sbatch, squeue, sinfo, scancel):
        os.chmod(tool, 0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    env = {
        "scancel_calls": state_dir / "scancel_calls",
        "state_dir": state_dir,
    }

    def set_squeue_states(states):
        (state_dir / "squeue_states").write_text("\n".join(states))
        (state_dir / "squeue_state").write_text("0")

    def set_sinfo_output(output):
        (state_dir / "sinfo_output").write_text(output)

    env["set_squeue_states"] = set_squeue_states
    env["set_sinfo_output"] = set_sinfo_output
    return env


# ---------------------------------------------------------------------------
# Config / Server factories
# ---------------------------------------------------------------------------

@pytest.fixture
def make_config(tmp_path):
    """Factory building a valid ``ConfigRoot`` (no file I/O)."""
    from server.utils.config import ConfigRoot

    def _make(
        routes_kind="openai", workers=None, security=None, slurm_defaults=None,
        **app_overrides
    ):
        if workers is None:
            workers = {
                "testgroup": {
                    "workers": ["fake-node-0", "fake-node-1"],
                    "commands": ["echo hello"],
                }
            }
        return ConfigRoot(
            application={
                "host": "127.0.0.1",
                "port": 11435,
                "routes_kind": routes_kind,
                **app_overrides,
            },
            logging={
                "level": "debug",
                "route_prefix_filter": ["/status"],
            },
            security=(
                security
                if security is not None
                else {
                    "use_owui_creds": False,
                    "enable_token_auth": False,
                }
            ),
            slurm_defaults={
                "job_name": "test-job",
                "port": 8080,
                "partition": "test",
                "out_dir": str(tmp_path / "slurm_out"),
                "socket_dir": str(tmp_path / "sockets"),
                "timeout": 1,
                "max_requests": 2,
                "priority": 0,
                **(slurm_defaults or {}),
            },
            slurm_workers=workers,
        )

    return _make


@pytest.fixture
def make_server(make_config, tmp_path):
    """Factory building a ``Server`` whose workers are inert (no SLURM)."""
    from server.server import Server

    def _make(routes_kind="openai", **kwargs):
        config = make_config(routes_kind=routes_kind, **kwargs)
        return Server(config)

    return _make
