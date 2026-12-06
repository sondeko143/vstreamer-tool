import subprocess
import sys
from asyncio import Queue
from asyncio import TaskGroup
from asyncio import sleep
from asyncio import timeout
from contextlib import asynccontextmanager
from types import ModuleType
from uuid import uuid4

import pytest

from vspeech.config import Config
from vspeech.config import TranslationConfig
from vspeech.config import TranslationWorkerType
from vspeech.shared_context import EventAddress
from vspeech.shared_context import EventType
from vspeech.shared_context import Params
from vspeech.shared_context import SharedContext
from vspeech.shared_context import WorkerInput
from vspeech.worker.translation import create_translation_task
from vspeech.worker.translation import gather_blocks
from vspeech.worker.translation import select_backend


def _input(text: str, source: str = "ja", target: str = "en") -> WorkerInput:
    return WorkerInput.model_construct(
        input_id=uuid4(),
        current_event=EventAddress(
            EventType.translation,
            params=Params(source_language_code=source, target_language_code=target),
        ),
        following_events=[],
        text=text,
        trace_id="",
    )


def test_importing_dispatcher_loads_no_backend_client():
    code = (
        "import sys, vspeech.worker.translation;"
        "bad = [m for m in ('google.cloud.translate_v3', 'httpx') if m in sys.modules];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


async def test_gather_blocks_merges_same_language_pair_only():
    queue: Queue[WorkerInput] = Queue()
    for text, target in (("a", "en"), ("b", "en"), ("c", "fr")):
        queue.put_nowait(_input(text, target=target))
    config = TranslationConfig(sec_await_next_text=1)
    blocks = await gather_blocks(config, queue)
    assert [(b.text, b.target_language_code) for b in blocks] == [
        ("ab", "en"),
        ("c", "fr"),
    ]


def test_plamo_selection_never_falls_back_to_google():
    with pytest.raises(NotImplementedError):
        select_backend(TranslationWorkerType.PLAMO)


async def test_reload_rebuilds_with_new_worker_type(monkeypatch):
    opened: list[str] = []

    @asynccontextmanager
    async def open_fake(context):
        opened.append("gcp")

        async def translate_blocks(blocks):
            for block in blocks:
                yield block, block.text.upper()

        yield translate_blocks

    fake = ModuleType("vspeech.worker.translation_gcp")
    fake.open_gcp_backend = open_fake  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vspeech.worker.translation_gcp", fake)

    context = SharedContext(config=Config())
    context.running.set()
    with pytest.RaisesGroup(NotImplementedError):
        async with TaskGroup() as tg:
            create_translation_task(tg, context)
            worker = context.workers["translation"]
            worker.in_queue.put_nowait(_input("hi"))
            async with timeout(10):
                out = await context.sender_queue.get()
            assert out.text == "HI"
            assert opened == ["gcp"]

            # Flip the backend and flag a reload: the next loop must pick up PLAMO,
            # which is not implemented yet, so the worker fails loudly instead of
            # carrying on with the old backend.
            context.config.translation.worker_type = TranslationWorkerType.PLAMO
            worker.need_reload = True
            worker.in_queue.put_nowait(_input("again"))
            async with timeout(10):
                await sleep(30)
