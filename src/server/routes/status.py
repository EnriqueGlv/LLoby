from fastapi.responses import FileResponse, PlainTextResponse, HTMLResponse, JSONResponse
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import time
import tomllib


HTML_DIR = Path(__file__).resolve().parents[2] / "html"
STATUS_HTML = (HTML_DIR / "status.html").read_text(encoding="utf-8")
STATUS_CSS = HTML_DIR / "status.css"


def project_version():
    try:
        return version("dalek-inference-server")
    except PackageNotFoundError:
        project_file = Path(__file__).resolve().parents[3] / "pyproject.toml"
        with project_file.open("rb") as file:
            return tomllib.load(file)["project"]["version"]


def timeout_string(start, timeout):
    delta = datetime.now() - start
    elapsed_seconds = int(delta.total_seconds())
    time_left = max(0, timeout*60 - elapsed_seconds)
    
    h = time_left // 3600
    m = (time_left % 3600) // 60
    s = time_left % 60

    return f"{h:02}:{m:02}:{s:02}"


def init_status_routes(server):
    """ 
    Init status routes:
    - /             health check and version
    - /status/json  status in json format
    - /status       html
    - /status/raw   plain text (for curl from terminal)
    """
    auth_enabled = (
        server.config.security.use_owui_creds
        or server.config.security.enable_token_auth
    )

    @server.app.get("/")
    async def api_root():
        return {"message": f"LLoby v{project_version()} is Running !"}

    def status_data():
        workers_status = []

        for w in server.workers_list:

            w_status = {}
            w_status["node"]    = w.node
            w_status["status"]  = w.status.name
            w_status["model"]   = w.model
            w_status["jobid"]   = "None" if w.jobid == None else w.jobid
            w_status["timeout"] = "--:--:--" if w.timeout_start == -1 else timeout_string(w.timeout_start, w.timeout)
            w_status["concu"]  = str(w.concurrency)
            w_status["maxreqs"] = str(w.max_requests)

            if auth_enabled:
                w_status["requests"] = [
                    {
                        "user": request["user"],
                        "path": request["path"],
                        "duration_seconds": round(
                            time.monotonic() - request["started_at"], 1
                        ),
                    }
                    for request in server.active_requests.values()
                    if request["worker"] == w.node
                ]

            workers_status.append(w_status)

        return workers_status

    @server.app.get("/status/json")
    async def api_status():
        """Return worker status and active request details when auth is enabled."""
        return JSONResponse(status_data())

    @server.app.get("/status", response_class=HTMLResponse)
    async def status_html():
        return STATUS_HTML

    @server.app.get("/status.css", response_class=FileResponse)
    async def status_css():
        return FileResponse(STATUS_CSS, media_type="text/css")

    @server.app.get("/status/txt", response_class=PlainTextResponse)
    async def status_raw():
        data = status_data()

        lines = [
            f"{'Worker':<16} {'Status':<9} {'Model':<26} {'Job ID':<8} {'Timeout':<9} {'#Requests':<10} {'Max Reqs':<8}"
        ]
        
        for w in data:
            lines.append(
                f"{w["node"]:<16} "
                f"{w["status"]:<9} "
                f"{w["model"]:<26} "
                f"{w["jobid"]:<8} "
                f"{w["timeout"]:<9} "
                f"{w["concu"]:<10} "
                f"{w["maxreqs"]:<8}"
            )
            if auth_enabled:
                for request in w["requests"]:
                    lines.append(
                        f"  {request['user']} {request['path']} "
                        f"{request['duration_seconds']:.0f}s"
                    )

        return "\n".join(lines) + "\n"

