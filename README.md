# LLoby

LLoby is a lightweight LLM inference gateway for SLURM-managed GPU clusters. It starts configurable inference runtimes ([Ollama](https://ollama.com/), [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm) ...) on compute nodes and proxies OpenAI-compatible requests to them over Unix sockets. LLoby dynamically handles SLURM allocations, monitoring, request proxying and user authentication via tokens. LLoby is designed to minimize the impact of inference jobs on cluster load, granting higher priority to all non-LLoby jobs.

![LLoby structure](assets/lloby-structure.png)

> [!NOTE]
> The Lloby project was originally designed for the [Dalek cluster](https://dalek.proj.lip6.fr/), and deployment on other environments may require specific cluster configuration.

## Features

- Dynamic worker allocation through `sbatch` and `sinfo`
- Model-aware routing across configured SLURM nodes
- OpenAI-compatible API mode
- Ollama API mode
- Unix-socket proxying to workers
- Streaming and non-streaming responses
- Optional OpenWebUI shared-secret authentication
- Optional bearer-token verification through an external command
- Per-worker concurrency limits and idle shutdown
- JSON, text, and HTML monitoring for worker status
- TLS support for the public HTTP server

## How it works

1. LLoby receives an API request on the front-end node.
2. The orchestrator finds or starts a worker containing the requested model.
3. The worker job starts the configured inference backend on a SLURM node.
4. LLoby opens an SSH local-forward Unix socket to the backend.
5. Requests are forwarded to the backend's HTTP API.
6. When a worker has no active requests for the configured timeout, LLoby
   cancels its SLURM job and releases the node.

The worker status page is available at `/status`; machine-readable status is
available at `/status/json` and `/status/txt`.

## Requirements

- Linux
- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- A SLURM cluster reachable from the front-end node
- `sbatch`, `squeue`, `sinfo`, and `scancel`
- SSH access to compute nodes
- An Open AI-compatible or Ollama-compatible runtime that can be started on the compute nodes
- Backend storage containing the model files

LLoby itself does not provision models or backend containers. Those are
configured in the SLURM worker commands.

## Installation

Clone the repository and install the development environment:

```sh
git clone <repository-url>
cd LLoby
uv sync --group dev
```

To install only the application dependencies:

```sh
uv sync
```

## Configuration

Copy `config_template.yaml` to a local configuration file, for example:

```sh
cp config_template.yaml config.yaml
```

Edit the application, security, SLURM default, and worker sections. Start the
server with:

```sh
uv run main.py --config config.yaml
```

The default configuration path is `config.yaml`.

### Application

Key application settings are:

- `application.host`: bind address
- `application.port`: public listening port
- `application.routes_kind`: `openai` or `ollama`
- `application.ssl-certfile` / `application.ssl-keyfile`: optional TLS files

### Worker groups

Each entry under `slurm_workers` defines a group of equivalent compute nodes
and the command that starts the inference backend. Shared values can be set in
`slurm_defaults` and overridden per group.

Important worker settings include:

- `workers`: SLURM node names
- `partition`: SLURM partition
- `job_name`: job name
- `port`: backend port
- `socket_dir`: Unix-socket directory
- `out_dir`: SLURM output directory
- `timeout`: idle lifetime in minutes
- `max_requests`: soft concurrency limit used to start more workers
- `priority`: lower values are preferred
- `ssh_strict_host_key_checking`: verify SSH host keys; defaults to `true`
- `commands`: shell commands run by `sbatch`

> [!CAUTION]
> Setting `ssh_strict_host_key_checking: false` disables host-key verification
for SSH worker tunnels and can expose users to [MITM](https://en.wikipedia.org/wiki/Man-in-the-middle_attack) attacks. Use it only in trusted environments.

### Authentication

> [!WARNING]
> Do not enable authentication with an unauthenticated HTTP transport on an
untrusted network. Store credentials outside the repository, restrict file
permissions, and prefer TLS for public deployments.

**Open WebUI Auth**:
- When `use_owui_creds=true`, LLoby accepts requests with a shared bearer token stored in `owui_token_file`. 
- User identity is trusted from `x-openwebui-user-name` header.
- Common setup: Share an Open WebUI instance to your team with [ENABLE_FORWARD_USER_INFO_HEADERS=true](https://docs.openwebui.com/reference/env-configuration/#security-variables) and add the LLoby connection with the contents of `owui_token_file` in the `Auth>Bearer` field.
- ⚠️ In Open WebUI,  Do not allow users to manage connections since they would be able to read the shared token.

**API token Auth**:
- `enable_token_auth` validates a bearer token by passing it to
`token_verif_cmd` on standard input. 
- This allows users to directly use LLoby endpoint, while being authenticated by their token specified in the "API key" field of any local OpenAI-compatible client (Copilot, OpenCode, OpenClaw...)  
- We provide an example script `verif_token.sh` which queries an LDAP server to check whether an API token is valid or not and the user it belongs to. 
- Make sure to adapt the script's configuration fields to match your LDAP configuration.
- To use your configured script, set `token_verif_cmd: "bash verif_tok.sh"` in `config.yml`.

The repository includes placeholder files `.secrets/lloby.tok.example` and
`.secrets/owui.tok.example`. Copy them to the configured runtime paths and
replace their contents with real credentials. The actual `.secrets/*.tok`
files are ignored by Git. On Linux, initialize absent files without overwriting
existing credentials with:

```sh
cp -n .secrets/lloby.tok.example .secrets/lloby.tok
cp -n .secrets/owui.tok.example .secrets/owui.tok
chmod 600 .secrets/lloby.tok .secrets/owui.tok
```

> [!NOTE]
> The Ollama and OpenAI API routes both enforce these configured authentication mechanisms. The status and health endpoints remain unauthenticated and should only be exposed on a trusted network or protected by an upstream proxy.

## API usage

In OpenAI-compatible mode, the server exposes routes such as:

- `GET /v1/models`
- `GET /v1/models/{model}`
- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /v1/embeddings`

In Ollama-compatible mode, supported routes include:

- `GET /api/version`
- `GET /api/tags`
- `GET /api/ps`
- `POST /api/generate`
- `POST /api/chat`
- `POST /api/embed`
- `POST /api/show`

The route set is selected by `application.routes_kind` at server startup.

## Monitoring

Open `http://<host>:<port>/status` for the HTML view.

Use the text view in a terminal:

```sh
curl http://<host>:<port>/status/txt
watch -n 1 curl -s http://<host>:<port>/status/txt
```

Use `/status/json` for structured status output.

## Testing

Run the complete test suite:

```sh
uv run pytest
```

The tests use fake SLURM commands and a temporary Unix-socket backend, so a
running SLURM cluster is not required. Production and secret configuration files
must not be used by tests.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and test conventions.

## Project state

LLoby is under active development and is primarily suitable for controlled
cluster deployments. Before production use, review:

- authentication and TLS configuration
- SLURM command and node configuration
- SSH host verification behavior
- worker failure and restart handling
- request concurrency and resource limits
- logging and operational observability

The package version and public status text are not yet generated from a
single canonical project version. A release process, packaged CLI entry point,
container image, CI workflow, license, and security policy still need to be
completed before a general public release.

## Contributing

Contributions are welcome through issues and pull requests. Read
[CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes.

Do not include tokens, SSH keys, certificates, LDAP bind passwords, private
host names, or real model-storage paths in issues or commits.