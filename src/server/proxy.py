import httpx
import logging
import time
from collections.abc import Callable
from fastapi import Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from .utils.config import HOP_BY_HOP_HEADERS
from .worker import Worker, WStatus


async def forward_request(
    path: str,
    request: Request,
    worker: Worker,
    isLLM: bool,
    logger: logging.Logger,
    on_complete: Callable[[], None] | None = None,
):
    """Forward request to a worker, handling both streaming and non-streaming responses."""

    # target = f"http://{worker.node}:{worker.port}"
    target = f"http://localhost:{worker.port}" # url using UNIX socket
    url = f"{target}/{path}"

    if request.url.query:
        url += f"?{request.url.query}"

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }

    body = await request.body()

    # Reuse persistent http client targeting worker's UNIX socket
    client = worker.get_client()

    try:
        upstream_request = client.build_request(
            method=request.method,
            url=url,
            headers=headers,
            content=body,
        )
        upstream_response = await client.send(upstream_request, stream=True)

    except Exception as e:
        logger.error(f"Error initiating upstream request: {e}")
        raise

    response_headers = {
        k: v
        for k, v in upstream_response.headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }
    content_type = upstream_response.headers.get("content-type", "")

    is_stream = any(
        ct in content_type
        for ct in ("text/event-stream", "application/x-ndjson", "application/jsonl")
    )

    # --- Shared cleanup

    cleanup_done = False

    async def cleanup(client_disconnected: bool = False):
        """
        Release upstream resources and reset worker state.
        Safe to call multiple times — runs only once.
        """
        nonlocal cleanup_done
        if cleanup_done:
            return
        cleanup_done = True

        try:
            await upstream_response.aclose()
        finally:
            try:
                if isLLM:
                    worker.decr_concurrency()
            finally:
                if on_complete is not None:
                    on_complete()

        if client_disconnected:
            logger.debug("Cleaned up after client disconnect.")
        else:
            logger.debug("Request forwarded successfully.")

    # --- Streaming path
    if is_stream:
        if not isLLM:
            logger.error("Non-LLM request returned a streaming response (unexpected).")

        async def iter_stream():
            logger.debug("iter_stream: start - entering stream loop")
            start_time = time.time()
            first_chunk = True
            first_chunk_time = None
            
            try:
                async for chunk in upstream_response.aiter_bytes():
                    if first_chunk:
                        first_chunk_time = time.time() - start_time
                        logger.debug(
                            f"iter_stream: ✓ first chunk received after {first_chunk_time:.2f}s "
                            f"(size={len(chunk)} bytes). "
                        )
                        first_chunk = False
                    yield chunk
                    
            except (httpx.ReadError, httpx.RemoteProtocolError, ClientDisconnect) as e:
                # Client disconnected mid-stream: trigger cleanup immediately
                # since the BackgroundTask may not run reliably after a broken connection.
                client_disconnected = isinstance(e, ClientDisconnect)
                logger.debug(
                    "Client disconnected mid-stream."
                    if client_disconnected
                    else f"Connection error during streaming: {e}"
                )
                await cleanup(client_disconnected=client_disconnected)

        async def close_stream():
            # Normal completion path: cleanup was not done yet.
            # On client disconnect, cleanup() already ran — this is a safe no-op.
            await cleanup()

        return StreamingResponse(
            iter_stream(),
            status_code=upstream_response.status_code,
            headers=response_headers,
            media_type=content_type,
            background=BackgroundTask(close_stream),
        )

    # --- Non-streaming path

    try:
        data = await upstream_response.aread()
    except ClientDisconnect:
        logger.debug("Client disconnected before response was sent.")
        await cleanup(client_disconnected=True)
        return
    except Exception as e:
        logger.error(f"Error reading response data: {e}")
        await cleanup()
        raise
    finally:
        # Covers any remaining path (e.g. unexpected exceptions not caught above).
        await cleanup()

    return Response(
        content=data,
        status_code=upstream_response.status_code,
        headers=response_headers,
        media_type=content_type or None,
        background=BackgroundTask(cleanup),
    )