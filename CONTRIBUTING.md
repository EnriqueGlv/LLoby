# Contributing to LLoby

## Development setup

LLoby requires Python 3.12 or newer and uses [uv](https://docs.astral.sh/uv/)
to manage its environment and dependencies. From the repository root, install
the application and its test dependencies with:

```sh
uv sync --group dev
```

## Running the tests

Run the complete test suite with:

```sh
uv run pytest
```

Run a specific test module or select tests by name when iterating:

```sh
uv run pytest tests/test_worker.py
uv run pytest -k authentication
```

Pytest and pytest-asyncio are listed in the `dev` dependency group in
`pyproject.toml`. Pytest is configured to run asyncio tests automatically and
to use a function-scoped event loop.

## Test design

The test suite checks configuration loading and validation, authentication,
worker lifecycle and concurrency, orchestrator scheduling, request forwarding,
and the HTTP routes. Tests should exercise observable behavior and use the
existing fixtures where possible.

The tests are designed to run without a SLURM cluster, a live inference
backend, or network access. The shared fixtures in `tests/conftest.py`:

- put fake `sbatch`, `squeue`, `sinfo`, and `scancel` commands on the test
  process's `PATH`;
- serve a small fake inference backend over a temporary UNIX-domain socket;
- construct workers and server configuration under pytest's temporary
  directories.

The fake SLURM commands are shell scripts, so run the suite in an environment
with Bash and UNIX-domain socket support. Tests should not use production
configuration files, connect to real services, or depend on cluster state.

## Adding tests

Place tests in `tests/` and use the existing `make_worker`, `make_server`,
`fake_slurm`, and `worker_with_backend` fixtures instead of starting real
workers or services. For asynchronous functions, use `async def` tests; the
pytest asyncio configuration handles them without additional markers. Use
`tmp_path` for files and directories so test data is isolated and discarded
after the test.
