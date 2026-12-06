"""Google Cloud Translation backend of the translation worker (ADR-0098).

Chunk aggregation and the worker loop live in `vspeech.worker.translation`; this module
only owns the Google client and the per-block request.
"""

from asyncio import sleep
from collections.abc import AsyncGenerator
from collections.abc import AsyncIterator
from collections.abc import Sequence
from contextlib import asynccontextmanager
from html import unescape

from google.api_core.exceptions import BadRequest
from google.auth.credentials import Credentials as BaseCredentials
from google.cloud.exceptions import GoogleCloudError
from google.cloud.translate_v3 import TranslateTextRequest
from google.cloud.translate_v3 import TranslationServiceAsyncClient
from google.cloud.translate_v3.services.translation_service.transports import (
    TranslationServiceGrpcAsyncIOTransport,
)

from vspeech.exceptions import worker_startup
from vspeech.lib.gcp import GAPIC_DEFAULT_CHANNEL_OPTIONS
from vspeech.lib.gcp import create_auth_channel
from vspeech.lib.gcp import get_credentials
from vspeech.lib.telemetry import telemetry
from vspeech.logger import logger
from vspeech.shared_context import SharedContext
from vspeech.worker.translation import TranslateBlocks
from vspeech.worker.translation import TranslationBlock


async def translate_request(
    client: TranslationServiceAsyncClient,
    request: TranslateTextRequest,
    timeout: float,
    max_retry_count: int,
    retry_delay_sec: float,
):
    num_retries = 0
    while True:
        try:
            return await client.translate_text(request=request, timeout=timeout)
        except BadRequest:
            raise
        except GoogleCloudError as e:
            if max_retry_count <= num_retries:
                raise
            num_retries += 1
            # Transient (e.g. a 503 when an idle gap resets the auth-metadata
            # connection) — we retry, so log ONE concise WARNING line instead of
            # a full ERROR traceback that floods the log on every idle reconnect.
            # A genuine failure (retries exhausted) still surfaces via the
            # caller's `except GoogleCloudError` with a full traceback.
            logger.warning(
                "translation transient error, retrying (%d/%d): %s",
                num_retries,
                max_retry_count,
                e,
            )
            await sleep(retry_delay_sec)


def create_translation_client(
    credentials: BaseCredentials,
) -> TranslationServiceAsyncClient:
    """Build the translation client on top of an auth channel whose token refresh
    retries.

    Leaving it to `TranslationServiceAsyncClient(credentials=...)` makes api_core
    construct `Request()` with no arguments, so the token refresh runs on a bare
    `requests.Session` with no retries. That is where the window of grabbing a
    roughly-one-hour-idle pooled connection and dying with ConnectionReset lives (see
    `_AUTH_RETRY` in `vspeech.lib.gcp`), so we build the channel ourselves and inject it.

    When an actual `aio.Channel` is passed as the transport, the library ignores
    credentials and uses that channel (`_ignore_credentials`) -- i.e. the auth path
    becomes entirely ours.
    """
    transport = TranslationServiceGrpcAsyncIOTransport
    channel = create_auth_channel(
        credentials,
        host=transport.DEFAULT_HOST,
        scopes=transport.AUTH_SCOPES,
        options=GAPIC_DEFAULT_CHANNEL_OPTIONS,
    )
    return TranslationServiceAsyncClient(transport=transport(channel=channel))


@asynccontextmanager
async def open_gcp_backend(
    context: SharedContext,
) -> AsyncIterator[TranslateBlocks]:
    """Google Cloud Translation backend (`TranslationBackend`)."""
    gcp_config = context.config.gcp
    with worker_startup("translation"):
        credentials, project_id = get_credentials(gcp_config)
        client = create_translation_client(credentials)
    logger.info("translation worker [google] started")

    async def translate_blocks(
        blocks: Sequence[TranslationBlock],
    ) -> AsyncGenerator[tuple[TranslationBlock, str]]:
        requests = [
            TranslateTextRequest(
                contents=[b.text],
                source_language_code=b.source_language_code,
                target_language_code=b.target_language_code,
                parent=f"projects/{project_id}",
            )
            for b in blocks
        ]
        try:
            for request, block in zip(requests, blocks):
                logger.debug("translating... %s", block.text)
                with telemetry.timer("translation", trace_id=block.original.trace_id):
                    response = await translate_request(
                        client=client,
                        request=request,
                        timeout=gcp_config.request_timeout,
                        max_retry_count=gcp_config.max_retry_count,
                        retry_delay_sec=gcp_config.retry_delay_sec,
                    )
                translated = unescape(
                    "".join(
                        [
                            translation.translated_text
                            for translation in response.translations
                        ]
                    )
                )
                logger.info("translatedOutput: %s -> %s", block.text, translated)
                yield block, translated
        except GoogleCloudError as e:
            logger.exception(e)

    try:
        yield translate_blocks
    finally:
        # Release the gRPC channel on reload / cancellation.
        await client.transport.close()
