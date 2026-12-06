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
) -> str:
    """POST one chat completion and return the raw content ("" when it is null).

    Timeouts, connection errors and HTTP 5xx are retried up to `max_retry_count` times;
    HTTP 4xx and everything else raise at once.
    """
    num_retries = 0
    while True:
        try:
            response = await client.post("/v1/chat/completions", json=payload)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if content is not None and not isinstance(content, str):
                # e.g. a list of content parts: not a translation we can use
                raise TypeError(f"content が文字列ではありません: {type(content)!r}")
            return content or ""
        except (httpx.HTTPStatusError, httpx.TransportError) as e:
            if not _is_transient(e) or config.max_retry_count <= num_retries:
                raise
            num_retries += 1
            logger.warning(
                "translation transient error, retrying (%d/%d): %s",
                num_retries,
                config.max_retry_count,
                repr(e),
            )
            await sleep(config.retry_delay_sec)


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
    async with httpx.AsyncClient(
        base_url=config.base_url,
        timeout=config.request_timeout,
        transport=transport,
    ) as client:
        with worker_startup("translation"):
            try:
                health = await client.get("/health")
                health.raise_for_status()
                # The first request after server start is slow; pay for it here, not
                # on the first utterance.
                await request_translation(
                    client,
                    config,
                    build_payload(config, WARMUP_TEXT, "ja", "en"),
                )
            except (
                httpx.HTTPError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
            ) as e:
                # includes a 200 reply that is not a chat completion
                raise RuntimeError(
                    f"PLaMo サーバー ({config.base_url}) の起動確認に失敗しました: {e!r}"
                ) from e
        logger.info("translation worker [plamo] started")

        async def translate_blocks(
            blocks: Sequence[TranslationBlock],
        ) -> AsyncGenerator[tuple[TranslationBlock, str]]:
            for block in blocks:
                logger.debug("translating... %s", block.text)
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
                except httpx.HTTPError, KeyError, IndexError, TypeError, ValueError:
                    logger.exception("翻訳に失敗したため、この発話を破棄します")
                    continue
                translated = clean_translation(content)
                if not translated:
                    logger.warning("訳文が空のため破棄します: %s", block.text)
                    continue
                logger.info("translatedOutput: %s -> %s", block.text, translated)
                yield block, translated

        yield translate_blocks
