"""Tests for ``server.utils.auth``: Bearer-token and OpenWebUI authentication.

No real verification script is needed: small bash scripts are generated in
``tmp_path`` and invoked through ``token_verif_cmd``, exactly like in
production (``bash verif_tok.sh``).
"""

import logging
import os

import pytest
from fastapi import Request

from server.utils.auth import (
    AuthResult,
    _bearer_token,
    authenticate_request,
    authentication_error,
)
from server.utils.config import SecurityConfig


def make_request(headers: dict) -> Request:
    """Build a Starlette Request from a plain dict of headers."""
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "root_path": "",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "headers": [
            (k.lower().encode(), v.encode()) for k, v in headers.items()
        ],
    }
    return Request(scope)


# ---------------------------------------------------------------------------
# _bearer_token
# ---------------------------------------------------------------------------

class TestBearerToken:

    def test_no_header(self):
        assert _bearer_token(make_request({})) is None

    def test_valid_bearer(self):
        req = make_request({"Authorization": "Bearer abc123"})
        assert _bearer_token(req) == "abc123"

    def test_scheme_is_case_insensitive(self):
        req = make_request({"Authorization": "bearer abc123"})
        assert _bearer_token(req) == "abc123"

    def test_wrong_scheme(self):
        req = make_request({"Authorization": "Basic abc123"})
        assert _bearer_token(req) is None

    def test_missing_value(self):
        req = make_request({"Authorization": "Bearer"})
        assert _bearer_token(req) is None

    def test_whitespace_value(self):
        req = make_request({"Authorization": "Bearer   abc123  "})
        assert _bearer_token(req) == "abc123"


# ---------------------------------------------------------------------------
# authenticate_request — disabled
# ---------------------------------------------------------------------------

class TestAuthDisabled:

    @pytest.mark.asyncio
    async def test_no_security_configured(self):
        """With both auth mechanisms disabled, every request is accepted."""
        security = SecurityConfig()
        result = await authenticate_request(make_request({}), security, None)
        assert result.authenticated is True
        assert result.username is None


# ---------------------------------------------------------------------------
# authenticate_request — OpenWebUI credentials
# ---------------------------------------------------------------------------

class TestOwuiAuth:

    @pytest.mark.asyncio
    async def test_valid_token_and_username(self, tmp_path):
        token_file = tmp_path / "owui.tok"
        token_file.write_text("s3cret\n")
        security = SecurityConfig(
            use_owui_creds=True, owui_token_file=str(token_file)
        )
        req = make_request({
            "Authorization": "Bearer s3cret",
            "X-OpenWebUI-User-Name": "alice",
        })
        result = await authenticate_request(req, security, None)
        assert result.authenticated is True
        assert result.username == "alice"

    @pytest.mark.asyncio
    async def test_wrong_token(self, tmp_path):
        token_file = tmp_path / "owui.tok"
        token_file.write_text("s3cret")
        security = SecurityConfig(
            use_owui_creds=True, owui_token_file=str(token_file)
        )
        req = make_request({
            "Authorization": "Bearer wrong",
            "X-OpenWebUI-User-Name": "alice",
        })
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False

    @pytest.mark.asyncio
    async def test_missing_username_header(self, tmp_path):
        token_file = tmp_path / "owui.tok"
        token_file.write_text("s3cret")
        security = SecurityConfig(
            use_owui_creds=True, owui_token_file=str(token_file)
        )
        req = make_request({"Authorization": "Bearer s3cret"})
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False

    @pytest.mark.asyncio
    async def test_token_file_missing(self, tmp_path):
        security = SecurityConfig(
            use_owui_creds=True, owui_token_file=str(tmp_path / "nope.tok")
        )
        req = make_request({
            "Authorization": "Bearer s3cret",
            "X-OpenWebUI-User-Name": "alice",
        })
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False
        assert result.error == "authentication configuration error"


# ---------------------------------------------------------------------------
# authenticate_request — external verification script
# ---------------------------------------------------------------------------

@pytest.fixture
def verif_script(tmp_path):
    """A verification script that accepts the token 'good' for user 'alice'."""
    script = tmp_path / "verif.sh"
    script.write_text(
        "#!/bin/bash\n"
        "read t\n"
        'if [ "$t" = "good" ]; then\n'
        '  echo "true alice"\n'
        "else\n"
        '  echo "false"\n'
        "fi\n"
    )
    os.chmod(script, 0o755)
    return f"bash {script}"


class TestScriptAuth:

    @pytest.mark.asyncio
    async def test_valid_token(self, verif_script):
        security = SecurityConfig(enable_token_auth=True, token_verif_cmd=verif_script)
        req = make_request({"Authorization": "Bearer good"})
        result = await authenticate_request(req, security, None)
        assert result.authenticated is True
        assert result.username == "alice"

    @pytest.mark.asyncio
    async def test_invalid_token(self, verif_script):
        security = SecurityConfig(enable_token_auth=True, token_verif_cmd=verif_script)
        req = make_request({"Authorization": "Bearer bad"})
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False

    @pytest.mark.asyncio
    async def test_no_token(self, verif_script):
        security = SecurityConfig(enable_token_auth=True, token_verif_cmd=verif_script)
        req = make_request({})
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_token_with_special_chars_rejected(self, verif_script):
        """Tokens containing shell metacharacters are rejected before the
        script is even invoked (regex ``[a-zA-Z0-9]+``)."""
        security = SecurityConfig(enable_token_auth=True, token_verif_cmd=verif_script)
        req = make_request({"Authorization": "Bearer bad;rm -rf /"})
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False
        assert result.error == "Wrong token format"

    @pytest.mark.asyncio
    async def test_script_nonzero_exit(self, tmp_path):
        script = tmp_path / "fail.sh"
        script.write_text("#!/bin/bash\nread t\nexit 1\n")
        os.chmod(script, 0o755)
        security = SecurityConfig(
            enable_token_auth=True, token_verif_cmd=f"bash {script}"
        )
        req = make_request({"Authorization": "Bearer good"})
        result = await authenticate_request(req, security, logging.getLogger("test-auth"))
        assert result.authenticated is False

    @pytest.mark.asyncio
    async def test_empty_verif_cmd(self):
        security = SecurityConfig(enable_token_auth=True, token_verif_cmd="")
        req = make_request({"Authorization": "Bearer good"})
        result = await authenticate_request(req, security, None)
        assert result.authenticated is False
        assert result.error == "token_verif_cmd is empty"


# ---------------------------------------------------------------------------
# authentication_error
# ---------------------------------------------------------------------------

class TestAuthenticationError:

    def test_401_response(self):
        result = AuthResult(False, error="missing or invalid authentication credentials")
        response = authentication_error(result)
        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "Bearer"

    def test_error_detail_propagated(self):
        response = authentication_error(AuthResult(False, error="boom"))
        assert b"boom" in response.body
