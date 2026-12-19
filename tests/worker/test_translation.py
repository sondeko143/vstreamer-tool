import subprocess
import sys
from asyncio import Event
from asyncio import Queue
from asyncio import TaskGroup
from asyncio import timeout
from contextlib import asynccontextmanager
from types import ModuleType
from uuid import uuid4

import pytest

from vspeech.config import Config
from vspeech.config import TranslationConfig
from vspeech.config import TranslationWorkerType
from vspeech.exceptions import WorkerShutdown
from vspeech.lib.command import process_command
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
    config = TranslationConfig(sec_await_next_text=0)
    blocks = await gather_blocks(config, queue)
    assert [(b.text, b.target_language_code) for b in blocks] == [
        ("ab", "en"),
        ("c", "fr"),
    ]


async def test_gather_blocks_stops_at_the_chunk_cap_alone():
    queue: Queue[WorkerInput] = Queue()
    for _ in range(20):
        queue.put_nowait(_input("x"))
    config = TranslationConfig(
        sec_await_next_text=0, max_sec_await_total=3600, max_n_chunk_await_total=2
    )
    blocks = await gather_blocks(config, queue)
    # The first chunk, then the cap (inclusive, so max + 1) of absorbed ones. The time
    # budget is nowhere near spent: either cap ends the gathering by itself.
    assert [b.text for b in blocks] == ["x" * 4]
    assert queue.qsize() == 16


async def test_gather_blocks_stops_at_the_time_cap_alone(monkeypatch):
    # Every wait takes 0.3s on this clock: sub-second waits must still add up.
    ticks = iter(range(1000))
    monkeypatch.setattr(
        "vspeech.worker.translation.monotonic", lambda: next(ticks) * 0.3
    )
    queue: Queue[WorkerInput] = Queue()
    for _ in range(20):
        queue.put_nowait(_input("x"))
    config = TranslationConfig(
        sec_await_next_text=0, max_sec_await_total=1, max_n_chunk_await_total=1000
    )
    blocks = await gather_blocks(config, queue)
    # 0.3 + 0.3 + 0.3 is within the 1s budget, the fourth wait takes it past.
    assert [b.text for b in blocks] == ["x" * 5]
    assert queue.qsize() == 15


def test_plamo_selection_returns_the_plamo_backend():
    from vspeech.worker.translation_plamo import open_plamo_backend

    assert select_backend(TranslationWorkerType.PLAMO) is open_plamo_backend


def _fake_backend(name: str, opened: list[str], suffix: str = ""):
    @asynccontextmanager
    async def open_fake(context):
        opened.append(name)

        async def translate_blocks(blocks):
            for block in blocks:
                yield block, block.text.upper() + suffix

        yield translate_blocks

    return open_fake


async def test_reload_rebuilds_with_new_worker_type(monkeypatch):
    opened: list[str] = []
    gcp = ModuleType("vspeech.worker.translation_gcp")
    gcp.open_gcp_backend = _fake_backend("gcp", opened)  # ty: ignore[unresolved-attribute]
    plamo = ModuleType("vspeech.worker.translation_plamo")
    plamo.open_plamo_backend = _fake_backend("plamo", opened, "!")  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vspeech.worker.translation_gcp", gcp)
    monkeypatch.setitem(sys.modules, "vspeech.worker.translation_plamo", plamo)

    context = SharedContext(config=Config())
    context.config.translation.sec_await_next_text = 0
    context.running.set()
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            worker = context.workers["translation"]
            worker.in_queue.put_nowait(_input("hi"))
            async with timeout(10):
                out = await context.sender_queue.get()
            assert out.text == "HI"

            # Flip the backend and flag a reload: the next loop must use PLAMO.
            context.config.translation.worker_type = TranslationWorkerType.PLAMO
            worker.need_reload = True
            worker.in_queue.put_nowait(_input("again"))
            async with timeout(10):
                out = await context.sender_queue.get()
            # The reload flag is checked once per batch, after it, so this batch still
            # runs on the old backend; the next one is built on PLAMO.
            assert out.text == "AGAIN"
            worker.in_queue.put_nowait(_input("third"))
            async with timeout(10):
                out = await context.sender_queue.get()
            assert out.text == "THIRD!"
            assert opened == ["gcp", "plamo"]
            task.cancel()


def _install_backends(monkeypatch, gcp_backend, plamo_backend) -> None:
    gcp = ModuleType("vspeech.worker.translation_gcp")
    gcp.open_gcp_backend = gcp_backend  # ty: ignore[unresolved-attribute]
    plamo = ModuleType("vspeech.worker.translation_plamo")
    plamo.open_plamo_backend = plamo_backend  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vspeech.worker.translation_gcp", gcp)
    monkeypatch.setitem(sys.modules, "vspeech.worker.translation_plamo", plamo)


async def test_reload_during_a_batch_lets_the_batch_finish(monkeypatch):
    opened: list[str] = []
    closed: list[bool] = []
    kept = []  # keeps the generator referenced, so only an explicit aclose ends it

    @asynccontextmanager
    async def open_fake(context):
        opened.append("gcp")

        async def translate_blocks(blocks):
            try:
                for block in blocks:
                    # Flag a reload while the dispatcher is consuming this batch.
                    context.config.translation.worker_type = TranslationWorkerType.PLAMO
                    context.workers["translation"].need_reload = True
                    yield block, block.text
            finally:
                closed.append(True)

        def wrapper(blocks):
            gen = translate_blocks(blocks)
            kept.append(gen)
            return gen

        yield wrapper

    _install_backends(monkeypatch, open_fake, _fake_backend("plamo", opened, "!"))
    context = SharedContext(config=Config())
    context.config.translation.sec_await_next_text = 0
    context.running.set()
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            worker = context.workers["translation"]
            # Two languages -> two blocks of one batch (e.g. two target languages of
            # one utterance). The reload arriving during the first must not drop the
            # second.
            worker.in_queue.put_nowait(_input("a", target="en"))
            worker.in_queue.put_nowait(_input("b", target="fr"))
            async with timeout(10):
                first = await context.sender_queue.get()
                second = await context.sender_queue.get()
            assert [first.text, second.text] == ["a", "b"]
            assert closed == [True]
            worker.in_queue.put_nowait(_input("c"))
            async with timeout(10):
                out = await context.sender_queue.get()
            assert out.text == "C!"
            assert opened == ["gcp", "plamo"]
            task.cancel()


async def test_reload_is_honoured_when_the_backend_yields_nothing(monkeypatch):
    # e.g. the PLaMo server is down and every request fails: reload (pointing at a
    # working server) is the remedy, so it must not wait for a successful output.
    opened: list[str] = []
    batch_done = Event()

    @asynccontextmanager
    async def open_dead(context):
        opened.append("dead")

        async def translate_blocks(blocks):
            batch_done.set()
            return
            yield  # an async generator that yields nothing

        yield translate_blocks

    _install_backends(monkeypatch, open_dead, _fake_backend("plamo", opened, "!"))
    context = SharedContext(config=Config())
    context.config.translation.sec_await_next_text = 0
    context.running.set()
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            worker = context.workers["translation"]
            worker.in_queue.put_nowait(_input("lost"))
            async with timeout(10):
                await batch_done.wait()
            batch_done.clear()

            context.config.translation.worker_type = TranslationWorkerType.PLAMO
            worker.need_reload = True
            worker.in_queue.put_nowait(_input("also lost"))
            async with timeout(10):
                await batch_done.wait()
            worker.in_queue.put_nowait(_input("third"))
            async with timeout(5):
                out = await context.sender_queue.get()
            assert out.text == "THIRD!"
            assert opened == ["dead", "plamo"]
            task.cancel()


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [("plamo", "model", "other-model"), ("gcp", "max_retry_count", 99)],
)
async def test_reload_of_a_backend_section_flags_the_translation_worker(
    tmp_path, section, field, value
):
    context = SharedContext(config=Config())
    new_config = Config()
    setattr(getattr(new_config, section), field, value)
    config_file = tmp_path / "config.toml"
    config_file.write_text(new_config.export_to_toml(), encoding="utf-8")
    request = WorkerInput.model_construct(
        input_id=uuid4(),
        current_event=EventAddress(EventType.reload),
        following_events=[],
        text="",
        file_path=str(config_file),
        trace_id="",
    )
    async with TaskGroup() as tg:
        # Cancelled before it first runs, so no backend is opened; only the
        # registration (`configs_depends_on`) is under test.
        task = create_translation_task(tg, context)
        task.cancel()
        worker = context.workers["translation"]
        process_command(context, request)
        assert worker.need_reload is True


@pytest.mark.parametrize(
    ("source", "target"), [("ja", "ja"), ("JA", "ja"), ("zh_TW", "zh-tw")]
)
async def test_same_language_block_passes_through_without_the_backend(
    monkeypatch, source, target
):
    seen: list[str] = []

    @asynccontextmanager
    async def open_recording(context):
        async def translate_blocks(blocks):
            for block in blocks:
                seen.append(block.text)
                yield block, block.text.upper()

        yield translate_blocks

    _install_backends(monkeypatch, open_recording, open_recording)
    context = SharedContext(config=Config())
    context.config.translation.sec_await_next_text = 0
    context.running.set()
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            worker = context.workers["translation"]
            worker.in_queue.put_nowait(_input("same", source=source, target=target))
            worker.in_queue.put_nowait(_input("other", source="ja", target="en"))
            async with timeout(10):
                outs = [await context.sender_queue.get() for _ in range(2)]
            assert sorted(o.text for o in outs) == ["OTHER", "same"]
            assert seen == ["other"]
            task.cancel()


@pytest.mark.parametrize(
    ("source", "target"), [("zh-TW", "zh-CN"), ("ja-JP", "ja"), (None, "ja")]
)
async def test_language_pairs_not_known_to_be_equal_go_to_the_backend(
    monkeypatch, source, target
):
    _install_backends(monkeypatch, _fake_backend("gcp", []), _fake_backend("plamo", []))
    context = SharedContext(config=Config())
    context.config.translation.sec_await_next_text = 0
    context.running.set()
    request = _input("hi", target=target)
    request.current_event.params.source_language_code = source
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            context.workers["translation"].in_queue.put_nowait(request)
            async with timeout(10):
                out = await context.sender_queue.get()
            assert out.text == "HI"
            task.cancel()


async def test_blank_same_language_block_is_dropped(monkeypatch):
    _install_backends(monkeypatch, _fake_backend("gcp", []), _fake_backend("plamo", []))
    context = SharedContext(config=Config())
    context.config.translation.sec_await_next_text = 0
    context.running.set()
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            worker = context.workers["translation"]
            worker.in_queue.put_nowait(_input("  ", source="ja", target="ja"))
            worker.in_queue.put_nowait(_input("next", source="ja", target="en"))
            async with timeout(10):
                out = await context.sender_queue.get()
            assert out.text == "NEXT"
            assert context.sender_queue.empty()
            task.cancel()
