"""PLaMo 3 Translate backend of the translation worker (ADR-0096, ADR-0097).

The model is served by llama.cpp's `llama-server`; this module only speaks its
OpenAI-compatible Chat Completions endpoint over HTTP. Chunk aggregation and the worker
loop live in `vspeech.worker.translation`.
"""

from asyncio import sleep
from collections.abc import AsyncGenerator
from collections.abc import AsyncIterator
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any

import httpx

from vspeech.config import PlamoConfig
from vspeech.exceptions import worker_startup
from vspeech.lib.telemetry import telemetry
from vspeech.logger import logger
from vspeech.shared_context import SharedContext
from vspeech.worker.translation import TranslateBlocks
from vspeech.worker.translation import TranslationBlock

# PLaMo's chat template markers. They are fixed by the model, not user-tunable
# (ADR-0097), so they are not config.
STOP_TOKENS = ["<|plamo:tag|>", "<|plamo:bos|>"]
CONTROL_TOKEN_PREFIX = "<|plamo:"

WARMUP_TEXT = "こんにちは"

# llama-server answers /health with 503 while it is still loading the model, which takes
# seconds for an 8B model, so starting it together with vspeech must not fail on that.
# Only 503 is waited for (any other failure is immediate); the bound is a poll count, so
# the wait is about MODEL_LOAD_WAIT_SEC on top of the polls' own round trips.
HEALTH_POLL_INTERVAL_SEC = 1.0
MODEL_LOAD_WAIT_SEC = 60.0
# In router mode /health is the router's own and is 200 even while the model is loading;
# the chat request is held until the model is ready instead. So the warmup request gets
# the same allowance as its read timeout.

# Failures of the server or of the request (HTTP status, transport, decoding): an outage
# hits every utterance, so these are logged as one line without a traceback.
_SERVER_ERRORS = (httpx.HTTPError,)
# A 200 reply that is not a chat completion we can read.
_REPLY_SHAPE_ERRORS = (KeyError, IndexError, TypeError, ValueError)


def build_payload(
    config: PlamoConfig,
    text: str,
    source_language_code: str | None,
    target_language_code: str | None,
) -> dict[str, Any]:
    """The Chat Completions body. Template kwargs without a value are left out."""
    kwargs: dict[str, str] = {}
    if target_language_code:
        kwargs["target_lang"] = target_language_code
    if source_language_code:
        kwargs["source_lang"] = source_language_code
    if config.form is not None:
        kwargs["form"] = config.form.value
    return {
        "model": config.model,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": kwargs,
        "temperature": 0,
        "max_tokens": config.max_tokens,
        "stop": STOP_TOKENS,
    }


def clean_translation(content: str) -> str:
    """Strip whitespace and drop everything from a leaked control token onwards."""
    index = content.find(CONTROL_TOKEN_PREFIX)
    if index >= 0:
        content = content[:index]
    return content.strip()


def _is_transient(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)  # timeouts, connection errors


async def request_translation(
    client: httpx.AsyncClient,
    config: PlamoConfig,
    payload: dict[str, Any],
    timeout: httpx.Timeout | None = None,
) -> str:
    """POST one chat completion and return the raw content ("" when it is null).

    Timeouts, connection errors and HTTP 5xx are retried up to `max_retry_count` times;
    HTTP 4xx and everything else raise at once. `timeout` replaces the client's own.
    """
    num_retries = 0
    while True:
        try:
            response = await client.post(
                "/v1/chat/completions",
                json=payload,
                timeout=client.timeout if timeout is None else timeout,
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            content = choice["message"]["content"]
            if content is not None and not isinstance(content, str):
                # e.g. a list of content parts: not a translation we can use
                raise TypeError(f"content が文字列ではありません: {type(content)!r}")
            if choice.get("finish_reason") == "length":
                # Still usable, but the tail is missing.
                logger.warning(
                    "訳文が max_tokens (%d) で打ち切られました: %s",
                    config.max_tokens,
                    content,
                )
            return content or ""
        except _SERVER_ERRORS as e:
            if not _is_transient(e) or config.max_retry_count <= num_retries:
                raise
            num_retries += 1
            logger.warning(
                "翻訳リクエストが一時的に失敗したため再試行します (%d/%d): %r",
                num_retries,
                config.max_retry_count,
                e,
            )
            await sleep(config.retry_delay_sec)


async def wait_for_health(client: httpx.AsyncClient) -> None:
    """GET /health until it is not 503, for at most about MODEL_LOAD_WAIT_SEC.

    Raises `httpx.HTTPStatusError` on any other error status, or on 503 past the bound.
    """
    max_waits = int(MODEL_LOAD_WAIT_SEC / HEALTH_POLL_INTERVAL_SEC)
    waits = 0
    while True:
        response = await client.get("/health")
        if response.status_code != 503 or waits >= max_waits:
            response.raise_for_status()
            return
        if waits == 0:
            logger.info(
                "PLaMo サーバーがモデルを読み込み中です。最大 %d 秒待ちます",
                int(MODEL_LOAD_WAIT_SEC),
            )
        waits += 1
        await sleep(HEALTH_POLL_INTERVAL_SEC)


def create_client(
    config: PlamoConfig, transport: httpx.AsyncBaseTransport | None
) -> httpx.AsyncClient:
    try:
        return httpx.AsyncClient(
            base_url=config.base_url,
            timeout=config.request_timeout,
            transport=transport,
            # The server is on this machine or the LAN: a proxy from the environment
            # (HTTP_PROXY etc.) must not reroute it.
            trust_env=False,
        )
    except httpx.InvalidURL as e:
        raise RuntimeError(
            f"plamo.base_url ({config.base_url}) が URL として不正です: {e}"
        ) from e


@asynccontextmanager
async def open_plamo_backend(
    context: SharedContext,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[TranslateBlocks]:
    """PLaMo backend (`TranslationBackend`).

    `transport` exists so tests can inject `httpx.MockTransport`; production leaves it
    unset.
    """
    config = context.config.plamo
    with worker_startup("translation"):
        client = create_client(config, transport)
    async with client:
        with worker_startup("translation"):
            try:
                await wait_for_health(client)
                # The first request after server start is slow; pay for it here, not
                # on the first utterance.
                await request_translation(
                    client,
                    config,
                    build_payload(config, WARMUP_TEXT, "ja", "en"),
                    timeout=httpx.Timeout(
                        config.request_timeout,
                        read=max(config.request_timeout, MODEL_LOAD_WAIT_SEC),
                    ),
                )
            except (*_SERVER_ERRORS, *_REPLY_SHAPE_ERRORS) as e:
                # includes a 200 reply that is not a chat completion
                raise RuntimeError(
                    f"PLaMo サーバー ({config.base_url}) の起動確認に失敗しました: {e!r}"
                ) from e
        logger.info("翻訳ワーカー [plamo] を起動しました")

        async def translate_blocks(
            blocks: Sequence[TranslationBlock],
        ) -> AsyncGenerator[tuple[TranslationBlock, str]]:
            for block in blocks:
                if not block.text.strip():
                    logger.debug("原文が空のため翻訳しません")
                    continue
                logger.debug("翻訳中: %s", block.text)
                payload = build_payload(
                    config,
                    block.text,
                    block.source_language_code,
                    block.target_language_code,
                )
                try:
                    with telemetry.timer(
                        "translation", trace_id=block.original.trace_id
                    ):
                        content = await request_translation(client, config, payload)
                except _SERVER_ERRORS as e:
                    logger.error(
                        "PLaMo サーバー (%s) への翻訳リクエストに失敗したため、"
                        "この発話を破棄します: %r",
                        config.base_url,
                        e,
                    )
                    continue
                except _REPLY_SHAPE_ERRORS:
                    logger.exception(
                        "PLaMo サーバー (%s) の応答を読めなかったため、"
                        "この発話を破棄します",
                        config.base_url,
                    )
                    continue
                translated = clean_translation(content)
                if not translated:
                    logger.warning("訳文が空のため破棄します: %s", block.text)
                    continue
                logger.info("翻訳結果: %s -> %s", block.text, translated)
                yield block, translated

        yield translate_blocks
