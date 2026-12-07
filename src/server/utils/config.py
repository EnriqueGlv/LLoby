import os
import yaml
from typing import List, Dict, Optional, Any, Literal
from pydantic import BaseModel, Field, ValidationError, RootModel


# Headers to rebuild for forwarded requests
HOP_BY_HOP_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
}


# Data classes for config file
class ApplicationConfig(BaseModel):
    host: str
    port: int
    routes_kind: Literal["ollama", "openai"]
    ssl_certfile: Optional[str] = Field(default=None, alias="ssl-certfile")
    ssl_keyfile: Optional[str] = Field(default=None, alias="ssl-keyfile")

class LoggingConfig(BaseModel):
    level: str
    route_prefix_filter: List[str]

class SecurityConfig(BaseModel):
    use_owui_creds: bool = False
    owui_token_file: str = ""
    enable_token_auth: bool = False
    token_verif_cmd: str = ""

class SlurmDefaults(BaseModel):
    job_name: str
    port: int
    partition: str
    out_dir: str
    socket_dir: str
    timeout: int
    max_requests: int
    priority: int
    ssh_strict_host_key_checking: bool = True

class SlurmWorkerDetail(BaseModel):
    """The actual configuration inside a worker group."""
    workers: List[str]
    commands: List[str]
    # Optional parameters (fall back to slurm-defaults)
    job_name: Optional[str] = None
    port: Optional[int] = None
    partition: Optional[str] = None
    out_dir: Optional[str] = None
    socket_dir: Optional[str] = None
    timeout: Optional[int] = None
    max_requests: Optional[int] = None
    priority: Optional[int] = None
    ssh_strict_host_key_checking: Optional[bool] = None

class ConfigRoot(BaseModel):
    application: ApplicationConfig
    logging: LoggingConfig
    security: SecurityConfig = SecurityConfig()
    slurm_defaults: SlurmDefaults
    # Handle the list of dicts: [{'n4090': {...}}, {'a7900': {...}}]
    slurm_workers: Dict[str, SlurmWorkerDetail]


def load_config(file_path: str) -> ConfigRoot:
    try:
        with open(file_path, 'r') as f:
            # Load raw YAML
            raw_data = yaml.safe_load(f)
        
        # Validate and parse with Pydantic
        return ConfigRoot(**raw_data)

    except FileNotFoundError:
        print(f"Error: Configuration file '{file_path}' not found.")
        raise
    except yaml.YAMLError as e:
        print(f"Error: Invalid YAML syntax!\n{e}")
        raise
    except ValidationError as e:
        print(f"Error: Configuration validation failed!")
        # .errors() provides a list of exactly what went wrong and where
        for error in e.errors():
            location = " -> ".join(str(p) for p in error['loc'])
            message = error['msg']
            print(f"  [{location}]: {message}")
        raise
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise
