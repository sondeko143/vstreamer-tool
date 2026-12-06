import json
import logging
from asyncio import TaskGroup
from asyncio import timeout
from functools import partial
from uuid import uuid4

import httpx
import pytest

from vspeech.config import Config
from vspeech.config import PlamoForm
from vspeech.config import TranslationWorkerType
from vspeech.exceptions import WorkerShutdown
from vspeech.exceptions import WorkerStartupError
from vspeech.shared_context import EventAddress
from vspeech.shared_context import EventType
from vspeech.shared_context import Params
from vspeech.shared_context import SharedContext
from vspeech.shared_context import WorkerInput
from vspeech.worker import translation_plamo
from vspeech.worker.translation import TranslationBlock
from vspeech.worker.translation import create_translation_task
from vspeech.worker.translation_plamo import open_plamo_backend


class FakeServer:
    """Records every request; chat replies are consumed from `replies` (the last one
    repeats). A reply is a str (content), an int (HTTP status) or an exception."""

    def __init__(self, replies=("Hello",), health=200):
        self.replies = list(replies)
        self.health = health
        self.requests: list[httpx.Request] = []

    @property
    def chats(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == "/v1/chat/completions"]

    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.chats]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/health":
            if self.health == 200:
                return httpx.Response(200, json={"status": "ok"})
            return httpx.Response(self.health)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": "x"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": reply}}]},
        )


def _context(**plamo) -> SharedContext:
    context = SharedContext(config=Config())
    context.config.plamo.retry_delay_sec = 0
    for key, value in plamo.items():
        setattr(context.config.plamo, key, value)
    return context


def _block(
    text="こんにちは", source="ja", target="en", trace_id="t1"
) -> TranslationBlock:
    original = WorkerInput.model_construct(
        input_id=uuid4(),
        current_event=EventAddress(
            EventType.translation,
            params=Params(source_language_code=source, target_language_code=target),
        ),
        following_events=[],
        text=text,
        trace_id=trace_id,
    )
    return TranslationBlock(
        text=text,
        source_language_code=source,
        target_language_code=target,
        original=original,
    )


async def _translate(server: FakeServer, blocks, context=None):
    context = context or _context()
    async with open_plamo_backend(
        context, transport=httpx.MockTransport(server)
    ) as translate_blocks:
        return [item async for item in translate_blocks(blocks)]


async def test_request_matches_the_contract():
    server = FakeServer()
    context = _context(base_url="http://translate.example:9000", model="m")
    out = await _translate(server, [_block("おはよう", "ja", "en")], context)
    assert [t for _, t in out] == ["Hello"]
    request = server.chats[-1]
    assert str(request.url) == "http://translate.example:9000/v1/chat/completions"
    assert request.method == "POST"
    body = server.bodies()[-1]
    assert body == {
        "model": "m",
        "messages": [{"role": "user", "content": "おはよう"}],
        "chat_template_kwargs": {"target_lang": "en", "source_lang": "ja"},
        "temperature": 0,
        "max_tokens": context.config.plamo.max_tokens,
        "stop": ["<|plamo:tag|>", "<|plamo:bos|>"],
    }


async def test_missing_languages_are_not_sent():
    server = FakeServer()
    await _translate(server, [_block(source=None, target=None)])
    assert server.bodies()[-1]["chat_template_kwargs"] == {}
    server = FakeServer()
    await _translate(server, [_block(source=None, target="fr")])
    assert server.bodies()[-1]["chat_template_kwargs"] == {"target_lang": "fr"}
    server = FakeServer()
    await _translate(server, [_block(source="de", target=None)])
    assert server.bodies()[-1]["chat_template_kwargs"] == {"source_lang": "de"}


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        (None, {}),
        (PlamoForm.POLITE, {"form": "polite"}),
        (PlamoForm.PLAIN, {"form": "plain"}),
    ],
)
async def test_form_is_sent_only_when_configured(form, expected):
    server = FakeServer()
    await _translate(server, [_block()], _context(form=form))
    sent = server.bodies()[-1]["chat_template_kwargs"]
    assert {k: v for k, v in sent.items() if k == "form"} == expected


async def test_translation_is_stripped_and_keeps_the_original_input():
    server = FakeServer(replies=["  Hello there \n"])
    block = _block()
    out = await _translate(server, [block])
    assert out == [(block, "Hello there")]
    assert out[0][0].original is block.original


async def test_control_token_and_everything_after_it_is_dropped():
    server = FakeServer(replies=["Hello <|plamo:tag|> junk <|plamo:bos|>"])
    out = await _translate(server, [_block()])
    assert [t for _, t in out] == ["Hello"]


async def test_empty_translation_is_logged_and_not_forwarded(caplog):
    server = FakeServer(replies=["ok", "  \n", "second"])
    with caplog.at_level(logging.INFO):
        out = await _translate(server, [_block("a"), _block("b")])
    assert [b.text for b, _ in out] == ["b"]
    assert any("空" in r.getMessage() for r in caplog.records)


async def test_startup_fails_with_base_url_when_health_fails():
    server = FakeServer(health=503)
    context = _context(base_url="http://translate.example:9000")
    with pytest.raises(WorkerStartupError, match="translate.example:9000"):
        async with open_plamo_backend(context, transport=httpx.MockTransport(server)):
            pytest.fail("must not start")
    assert server.chats == []


async def test_startup_fails_when_server_is_unreachable():
    def refuse(request):
        raise httpx.ConnectError("refused")

    context = _context(base_url="http://translate.example:9000")
    with pytest.raises(WorkerStartupError, match="translate.example:9000"):
        async with open_plamo_backend(context, transport=httpx.MockTransport(refuse)):
            pytest.fail("must not start")


@pytest.mark.parametrize(
    "warmup_response",
    [
        httpx.Response(200, content=b"<html>not json</html>"),
        httpx.Response(200, json={"no": "choices"}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {}}]}),
    ],
    ids=["non-json", "no-choices", "empty-choices", "no-content"],
)
async def test_malformed_warmup_reply_fails_startup_with_base_url(warmup_response):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return warmup_response

    context = _context(base_url="http://translate.example:9000")
    with pytest.raises(WorkerStartupError, match="translate.example:9000"):
        async with open_plamo_backend(context, transport=httpx.MockTransport(handler)):
            pytest.fail("must not start")


async def test_startup_sends_one_warmup_translation():
    server = FakeServer()
    async with open_plamo_backend(_context(), transport=httpx.MockTransport(server)):
        pass
    assert [r.url.path for r in server.requests] == ["/health", "/v1/chat/completions"]


async def test_warmup_failure_is_a_startup_failure():
    server = FakeServer(replies=[400])
    with pytest.raises(WorkerStartupError):
        async with open_plamo_backend(
            _context(), transport=httpx.MockTransport(server)
        ):
            pytest.fail("must not start")


async def test_transient_errors_are_retried_with_one_warning_each(caplog):
    # replies: warmup ok, then timeout, 503, success
    server = FakeServer(replies=["warm", httpx.ReadTimeout("slow"), 503, "Hi"])
    with caplog.at_level(logging.DEBUG):
        out = await _translate(server, [_block()])
    assert [t for _, t in out] == ["Hi"]
    assert len(server.chats) == 4
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert all(r.exc_info is None for r in warnings)


async def test_retries_exhausted_drops_the_utterance_and_continues(caplog):
    server = FakeServer(replies=["warm", 503, 503, 503, "Next"])
    with caplog.at_level(logging.INFO):
        out = await _translate(
            server, [_block("a"), _block("b")], _context(max_retry_count=2)
        )
    assert [(b.text, t) for b, t in out] == [("b", "Next")]
    assert len(server.chats) == 5  # warmup + (1 + 2 retries) + next
    assert any(r.levelno >= logging.ERROR and r.exc_info for r in caplog.records)


async def test_non_string_content_drops_only_that_utterance(caplog):
    # A list of content parts is not a translation; it must not kill the worker.
    class Server(FakeServer):
        def __call__(self, request):
            if request.url.path == "/health" or len(self.chats) == 0:
                return super().__call__(request)
            self.requests.append(request)
            if len(self.chats) == 2:
                content = [{"type": "text", "text": "Hello"}]
            else:
                content = "Next"
            return httpx.Response(
                200, json={"choices": [{"message": {"content": content}}]}
            )

    server = Server(replies=["warm"])
    with caplog.at_level(logging.INFO):
        out = await _translate(server, [_block("a"), _block("b")])
    assert [(b.text, t) for b, t in out] == [("b", "Next")]
    assert any(r.levelno >= logging.ERROR for r in caplog.records)


async def test_dispatcher_keeps_the_followings_of_the_input(monkeypatch):
    server = FakeServer(replies=["Hello"])
    # The dispatcher calls the backend as `backend(context)`; inject the mock transport.
    monkeypatch.setattr(
        translation_plamo,
        "open_plamo_backend",
        partial(open_plamo_backend, transport=httpx.MockTransport(server)),
    )
    context = _context()
    context.config.translation.worker_type = TranslationWorkerType.PLAMO
    context.config.translation.sec_await_next_text = 1
    context.running.set()
    request = _block().original
    following = [[EventAddress(EventType.subtitle), EventAddress(EventType.tts)]]
    request.following_events = following
    with pytest.RaisesGroup(WorkerShutdown):
        async with TaskGroup() as tg:
            task = create_translation_task(tg, context)
            context.workers["translation"].in_queue.put_nowait(request)
            async with timeout(10):
                out = await context.sender_queue.get()
            task.cancel()
    assert out.text == "Hello"
    assert out.followings == following


async def test_http_4xx_is_not_retried_and_next_utterance_continues(caplog):
    server = FakeServer(replies=["warm", 400, "Next"])
    with caplog.at_level(logging.INFO):
        out = await _translate(server, [_block("a"), _block("b")])
    assert [(b.text, t) for b, t in out] == [("b", "Next")]
    assert len(server.chats) == 3
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(r.levelno >= logging.ERROR for r in caplog.records)


async def test_translation_timer_is_recorded_with_trace_id(
    enabled_telemetry, monkeypatch
):
    recorded: list[tuple[str, str]] = []
    original = enabled_telemetry.record

    def spy(stage, seconds, trace_id=""):
        recorded.append((stage, trace_id))
        original(stage, seconds, trace_id)

    monkeypatch.setattr(enabled_telemetry, "record", spy)
    await _translate(FakeServer(), [_block(trace_id="abc")])
    assert ("translation", "abc") in recorded


async def test_http_client_is_closed_on_exit(monkeypatch):
    clients: list[httpx.AsyncClient] = []
    real = httpx.AsyncClient

    class Spy(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            clients.append(self)

    monkeypatch.setattr(httpx, "AsyncClient", Spy)
    async with open_plamo_backend(
        _context(), transport=httpx.MockTransport(FakeServer())
    ):
        assert not clients[0].is_closed
    assert clients[0].is_closed


async def test_http_client_is_closed_when_startup_fails(monkeypatch):
    clients: list[httpx.AsyncClient] = []
    real = httpx.AsyncClient

    class Spy(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            clients.append(self)

    monkeypatch.setattr(httpx, "AsyncClient", Spy)
    with pytest.raises(WorkerStartupError):
        async with open_plamo_backend(
            _context(), transport=httpx.MockTransport(FakeServer(health=503))
        ):
            pass
    assert clients[0].is_closed
