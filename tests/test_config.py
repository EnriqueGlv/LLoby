"""Tests for ``server.utils.config``: YAML loading and Pydantic validation."""

import pytest

from server.utils.config import (
    ConfigRoot,
    HOP_BY_HOP_HEADERS,
    SlurmWorkerDetail,
    load_config,
)


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:

    def test_load_valid_yaml(self, tmp_path):
        """A well-formed YAML file is parsed into a ConfigRoot."""
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            """
application:
  host: "0.0.0.0"
  port: 11435
  routes_kind: "openai"
logging:
  level: "info"
  route_prefix_filter: ["/status"]
slurm_defaults:
  job_name: "job"
  port: 8080
  partition: "dalek"
  out_dir: "slurm_out"
  socket_dir: "sockets"
  timeout: 10
  max_requests: 10
  priority: 0
slurm_workers:
  n4090:
    workers: [node-0]
    commands: ["echo hi"]
"""
        )
        config = load_config(str(cfg_file))

        assert isinstance(config, ConfigRoot)
        assert config.application.port == 11435
        assert config.application.routes_kind == "openai"
        assert config.slurm_defaults.partition == "dalek"
        assert list(config.slurm_workers.keys()) == ["n4090"]
        assert config.slurm_workers["n4090"].workers == ["node-0"]

    def test_missing_file_raises(self, tmp_path):
        """A missing file raises FileNotFoundError (after printing an error)."""
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "does-not-exist.yaml"))

    def test_invalid_yaml_raises(self, tmp_path):
        """Broken YAML syntax raises a yaml.YAMLError."""
        import yaml

        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text("application: [unclosed")
        with pytest.raises(yaml.YAMLError):
            load_config(str(cfg_file))

    def test_validation_error_raises(self, tmp_path):
        """A YAML file missing required keys raises a pydantic ValidationError."""
        from pydantic import ValidationError

        cfg_file = tmp_path / "incomplete.yaml"
        cfg_file.write_text("application:\n  host: '0.0.0.0'\n")
        with pytest.raises(ValidationError):
            load_config(str(cfg_file))

    def test_ssl_alias(self, tmp_path):
        """The kebab-case keys ``ssl-certfile``/``ssl-keyfile`` are accepted."""
        cfg_file = tmp_path / "ssl.yaml"
        cfg_file.write_text(
            """
application:
  host: "0.0.0.0"
  port: 11435
  routes_kind: "ollama"
  ssl-certfile: "/certs/cert.pem"
  ssl-keyfile: "/certs/key.pem"
logging:
  level: "info"
  route_prefix_filter: []
slurm_defaults:
  job_name: "job"
  port: 8080
  partition: "p"
  out_dir: "o"
  socket_dir: "s"
  timeout: 1
  max_requests: 1
  priority: 0
slurm_workers:
  g:
    workers: [n0]
    commands: ["echo"]
"""
        )
        config = load_config(str(cfg_file))
        assert config.application.ssl_certfile == "/certs/cert.pem"
        assert config.application.ssl_keyfile == "/certs/key.pem"


# ---------------------------------------------------------------------------
# ConfigRoot / SlurmWorkerDetail
# ---------------------------------------------------------------------------

class TestConfigModels:

    def test_routes_kind_is_restricted(self):
        """``routes_kind`` only accepts "ollama" or "openai"."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ConfigRoot(
                application={"host": "h", "port": 1, "routes_kind": "bogus"},
                logging={"level": "info", "route_prefix_filter": []},
                slurm_defaults={
                    "job_name": "j", "port": 1, "partition": "p",
                    "out_dir": "o", "socket_dir": "s",
                    "timeout": 1, "max_requests": 1, "priority": 0,
                },
                slurm_workers={"g": {"workers": ["n"], "commands": ["c"]}},
            )

    def test_security_defaults(self):
        """The ``security`` section is optional and defaults to disabled."""
        config = ConfigRoot(
            application={"host": "h", "port": 1, "routes_kind": "openai"},
            logging={"level": "info", "route_prefix_filter": []},
            slurm_defaults={
                "job_name": "j", "port": 1, "partition": "p",
                "out_dir": "o", "socket_dir": "s",
                "timeout": 1, "max_requests": 1, "priority": 0,
            },
            slurm_workers={"g": {"workers": ["n"], "commands": ["c"]}},
        )
        assert config.security.use_owui_creds is False
        assert config.security.enable_token_auth is False

    def test_worker_detail_optional_fields(self):
        """Worker groups may omit fields that fall back to slurm_defaults."""
        detail = SlurmWorkerDetail(workers=["n0"], commands=["echo"])
        assert detail.port is None
        assert detail.priority is None
        assert detail.workers == ["n0"]

    def test_hop_by_hop_headers(self):
        """The hop-by-hop header set contains the standard entries."""
        assert "host" in HOP_BY_HOP_HEADERS
        assert "content-length" in HOP_BY_HOP_HEADERS
        assert "connection" in HOP_BY_HOP_HEADERS
        assert "transfer-encoding" in HOP_BY_HOP_HEADERS
