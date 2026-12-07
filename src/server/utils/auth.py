import asyncio
import shlex
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse


@dataclass
class AuthResult:
    authenticated: bool
    username: str | None = None
    error: str | None = None


def _bearer_token(request: Request) -> str | None:
    authorization = request.headers.get("authorization")
    if not authorization:
        return None

    scheme, separator, value = authorization.partition(" ")
    if separator and scheme.lower() == "bearer" and value.strip():
        return value.strip()
    return None


def _username_from_script_output(output: str) -> str | None:
    parts = output.strip().split(maxsplit=1)
    if len(parts) == 2 and parts[0].lower() == "true":
        return parts[1].strip() or None
    return None


async def _verify_token_with_script(command: str, token: str, logger) -> AuthResult:
    try:
        argv = shlex.split(command)

        if not argv:
            return AuthResult(False, error="token_verif_cmd is empty")

        if not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9]+", token):
            return AuthResult(False, error="Wrong token format")

        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout, stderr = await asyncio.wait_for(process.communicate(input=token.encode("ascii") + b"\n"), timeout=10)

        if stderr:
            logger.warning(f"Error with token_verif_cmd: {stderr}")

        if process.returncode != 0:
            detail = stderr.decode(errors="replace").strip()
            logger.debug("verif script return non-zero error code")
            return AuthResult(False, error=detail or "token verification failed")

        output = stdout.decode(errors="replace").strip()
        # logger.debug(f"Script Output: {output}")
        parts = output.split(maxsplit=1)

        if not parts or parts[0].lower() != "true":
            return AuthResult(False)

        username = _username_from_script_output(output)
        if username is None:
            return AuthResult(False)

        return AuthResult(True, username=username)

    except asyncio.TimeoutError:
        logger.debug("token verification timed out")
        return AuthResult(False, error="token verification timed out")
    except (OSError, ValueError) as exc:
        logger.error(f"Token verification error: {exc}")
        return AuthResult(False, error=str(exc))


async def authenticate_request(request: Request, security, logger=None) -> AuthResult:
    """Authenticate an OpenWebUI request or a direct Bearer-token request."""

    if not security.use_owui_creds and not security.enable_token_auth:
        return AuthResult(True)

    if security.use_owui_creds:
        token = _bearer_token(request)
        username = request.headers.get("x-openwebui-user-name")

        if token and username:
            try:
                expected_token = Path(security.owui_token_file).read_text(encoding="utf-8").strip()
            except OSError as exc:
                if logger:
                    logger.error("Unable to read OpenWebUI token file: %s", exc)
                return AuthResult(False, error="authentication configuration error")

            if token == expected_token:
                return AuthResult(True, username=username)

    if security.enable_token_auth:
        token = _bearer_token(request)
        if token:
            return await _verify_token_with_script(security.token_verif_cmd, token, logger)

    return AuthResult(False, error="missing or invalid authentication credentials")


def authentication_error(result: AuthResult) -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={
            "error": "Unauthorized",
            "code": "INVALID_AUTH",
            "detail": result.error or "missing or invalid authentication credentials",
        },
        headers={"WWW-Authenticate": "Bearer"},
    )
