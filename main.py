import argparse
import uvicorn

from server.server import Server
from server.utils.config import load_config

if __name__ == "__main__":

    # Parse script arguments
    parser = argparse.ArgumentParser(description="Starts LLoby on SLURM front-end node.")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    args = parser.parse_args()

    # parse configuration
    config = load_config(args.config)

    # create server object
    server = Server(config)

    # start uvicorn server
    uvicorn.run(
        server.app,
        host = config.application.host,
        port = config.application.port,
        log_level = config.logging.level,
        ssl_certfile = config.application.ssl_certfile or None,
        ssl_keyfile = config.application.ssl_keyfile or None,
        timeout_graceful_shutdown=1,
    )