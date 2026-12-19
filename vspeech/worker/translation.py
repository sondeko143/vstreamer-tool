"""The translation worker's dispatcher (ADR-0098).

Three things live here, none of which touches a translation service:

* `TranslationBlock` / `gather_blocks`: the chunk-aggregation step shared by every
  backend (chunks with the same source/target language are merged into one block).
* `translation_worker`: the loop that gathers blocks, hands them to the selected
  backend and forwards the results. A block whose source and target language are the
  same is forwarded untranslated without reaching the backend (ADR-0099).
* `create_translation_task`: registers the worker.

A backend is a module that exposes an async context manager (`TranslationBackend`).
Entering it does the startup work (clients, credentials) and yields a `TranslateBlocks`
callable; leaving it is the cleanup. Backends are imported lazily by `worker_type`, so
this module imports neither the Google client nor httpx (same split as ADR-0040).
"""

from asyncio import CancelledError
from asyncio import Queue
from asyncio import TaskGroup
from asyncio import timeout
from collections.abc import AsyncGenerator
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from contextlib import aclosing
from dataclasses import dataclass
from time import monotonic

from vspeech.config import TranslationConfig
from vspeech.config import TranslationWorkerType
from vspeech.exceptions import shutdown_worker
from vspeech.logger import logger
from vspeech.shared_context import EventType
from vspeech.shared_context import SharedContext
from vspeech.shared_context import WorkerInput
from vspeech.shared_context import WorkerOutput


@dataclass
class TranslationBlock:
    """Chunks of one source/target language pair, merged into a single text."""

    text: str
    source_language_code: str | None
    target_language_code: str | None
    original: WorkerInput

    @staticmethod
    def from_transcribed_input(input: WorkerInput):
        return TranslationBlock(
            text=input.text,
            source_language_code=input.current_event.params.source_language_code,
            target_language_code=input.current_event.params.target_language_code,
            original=input,
        )

    def samey(self, other: TranslationBlock):
        return (
            self.source_language_code == other.source_language_code
            and self.target_language_code == other.target_language_code
        )

    def is_same_language(self) -> bool:
        """Whether source and target name the same language tag (ADR-0099).

        Only case and the `_`/`-` separator are ignored: `ja-JP` vs `ja` or `zh-TW` vs
        `zh-CN` are not treated as equal. An unset source is never equal.
        """
        if not self.source_language_code or not self.target_language_code:
            return False
        return _normalize_tag(self.source_language_code) == _normalize_tag(
            self.target_language_code
        )


def _normalize_tag(code: str) -> str:
    return code.strip().replace("_", "-").casefold()


type TranslateBlocks = Callable[
    [Sequence[TranslationBlock]], AsyncGenerator[tuple[TranslationBlock, str]]
]
"""What a backend provides once started.

Given the gathered blocks, yields `(block, translated_text)` one at a time, in order.
A backend handles its own recoverable failures (log and stop yielding for that batch);
anything it raises propagates and ends the worker.
"""

type TranslationBackend = Callable[
    [SharedContext], AbstractAsyncContextManager[TranslateBlocks]
]
"""`backend(context)` is entered once per (re)build of the worker: startup on enter,
cleanup on exit. It reads its own config sections from `context.config`."""


async def gather_blocks(
    config: TranslationConfig, in_queue: Queue[WorkerInput]
) -> list[TranslationBlock]:
    """Wait for one chunk, then keep absorbing chunks until either await budget (total
    seconds waited, number of chunks absorbed) runs out or the queue stays quiet for
    `sec_await_next_text`.

    The budgets are checked between chunks, so the time budget can be overshot by up
    to one `sec_await_next_text`.
    """
    transcribed = await in_queue.get()
    logger.info("Got a chunk %s.", transcribed.input_id)
    blocks: list[TranslationBlock] = [
        TranslationBlock.from_transcribed_input(transcribed)
    ]
    total_awaiting_time_sec = 0.0
    total_n_chunks = 0
    while (
        total_awaiting_time_sec <= config.max_sec_await_total
        and total_n_chunks <= config.max_n_chunk_await_total
    ):
        try:
            await_start_time = monotonic()
            async with timeout(config.sec_await_next_text):
                next_transc = await in_queue.get()
                next_block = TranslationBlock.from_transcribed_input(next_transc)
                try:
                    previous = next(b for b in blocks if b.samey(next_block))
                    logger.info("Got a next translation chunk.")
                    previous.text += next_block.text
                except StopIteration:
                    blocks.append(next_block)
            total_awaiting_time_sec += monotonic() - await_start_time
            total_n_chunks += 1
        except TimeoutError:
            logger.info("Timeout awaiting a next translation chunk.")
            break
    return blocks


def select_backend(worker_type: TranslationWorkerType) -> TranslationBackend:
    """Import and return the backend for `worker_type`.

    Imports are deferred so a configuration only needs the dependencies of the backend
    it selects.
    """
    if worker_type == TranslationWorkerType.GCP:
        from vspeech.worker.translation_gcp import open_gcp_backend

        return open_gcp_backend
    if worker_type == TranslationWorkerType.PLAMO:
        from vspeech.worker.translation_plamo import open_plamo_backend

        return open_plamo_backend
    raise ValueError(f"unknown translation worker_type: {worker_type!r}")


async def translation_worker(
    context: SharedContext,
    in_queue: Queue[WorkerInput],
    out_queue: Queue[WorkerOutput],
):
    try:
        while True:
            context.reset_need_reload()
            backend = select_backend(context.config.translation.worker_type)
            async with backend(context) as translate_blocks:
                while True:
                    gathered = await gather_blocks(context.config.translation, in_queue)
                    blocks: list[TranslationBlock] = []
                    for block in gathered:
                        if not block.is_same_language():
                            blocks.append(block)
                            continue
                        # Same language: nothing to translate, so the original text
                        # goes on unchanged without touching the backend (ADR-0099).
                        if not block.text.strip():
                            logger.debug("原文が空のため翻訳しません")
                            continue
                        logger.info(
                            "翻訳元と翻訳先が同じ (%s) ため、原文をそのまま渡します: %s",
                            block.target_language_code,
                            block.text,
                        )
                        worker_output = WorkerOutput.from_input(block.original)
                        worker_output.text = block.text
                        out_queue.put_nowait(worker_output)
                    # aclosing: if the loop is left by an exception (cancellation
                    # included), the backend's generator (e.g. an open HTTP response)
                    # is released now, not at GC time.
                    async with aclosing(translate_blocks(blocks)) as results:
                        async for block, translated in results:
                            worker_output = WorkerOutput.from_input(block.original)
                            worker_output.text = translated
                            out_queue.put_nowait(worker_output)
                    # Checked once per batch, whether or not the backend yielded
                    # anything: a backend whose every request fails (server down) must
                    # still pick up a reload, since reload is the remedy. The batch in
                    # flight is finished first, so a reload never drops its later blocks.
                    if context.need_reload:
                        break
            if not context.running.is_set():
                await context.running.wait()
    except CancelledError as e:
        raise shutdown_worker(e)


def create_translation_task(
    tg: TaskGroup,
    context: SharedContext,
):
    worker = context.add_worker(
        event=EventType.translation,
        configs_depends_on=["translation", "gcp", "plamo"],
    )
    task = tg.create_task(
        translation_worker(
            context, in_queue=worker.in_queue, out_queue=context.sender_queue
        ),
        name=worker.event.name,
    )
    return task
