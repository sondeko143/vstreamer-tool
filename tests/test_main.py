"""Regression tests for the vspeech entry point (`vspeech.main`)."""

import asyncio
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from vspeech.main import cmd


def test_cmd_creates_its_own_event_loop_without_a_current_one(tmp_path):
    """Python 3.14 startup regression.

    On Python 3.14 `asyncio.get_event_loop()` raises `RuntimeError` when the
    calling thread has no *current* event loop (3.14 removed the implicit loop
    creation). `cmd()` must therefore create and set its own loop so that
    `python -m vspeech` starts — a path the unit tests, the RVC golden, and the
    audio smoke all skip because none of them run the entry point.

    Clear the current loop, then assert `cmd()` gets PAST loop acquisition:
    with the server coroutine mocked to return immediately, `cmd()` terminates
    via `SystemExit` (its `exit(1)` after the coro returns) rather than raising
    `RuntimeError` at loop acquisition.
    """

    async def _noop_coro(config):
        return

    config_file = tmp_path / "config.toml"
    config_file.write_text("", encoding="utf-8")

    # No current event loop in this thread -> the removed get_event_loop()
    # behaviour would raise RuntimeError here on 3.14.
    asyncio.set_event_loop(None)
    try:
        with (
            patch("vspeech.main.vspeech_coro", _noop_coro),
            patch("vspeech.main.configure_logger"),
            patch("vspeech.main.telemetry.configure"),
        ):
            # click types Command.callback as Optional; it is set here.
            assert cmd.callback is not None
            with config_file.open("rb") as opened:
                with pytest.raises(SystemExit):
                    cmd.callback(config_file=opened)
    finally:
        # cmd() leaves its (now closed) loop as current; reset so we don't
        # hand a closed loop to the next test.
        asyncio.set_event_loop(None)


def test_a_requested_stop_is_not_logged_as_an_error(tmp_path):
    """Ctrl+C is the normal way to stop the pipeline, so it must not look like a failure.

    A service wrapper stops the process with Ctrl+C, which surfaces as
    `KeyboardInterrupt`. Logging that with `logger.exception` produced an ERROR
    with an empty message (`str(KeyboardInterrupt())` is "") plus a traceback on
    every ordinary stop, burying the real errors in the log.
    """

    async def _interrupted_coro(config):
        raise KeyboardInterrupt

    config_file = tmp_path / "config.toml"
    config_file.write_text("", encoding="utf-8")

    asyncio.set_event_loop(None)
    try:
        with (
            patch("vspeech.main.vspeech_coro", _interrupted_coro),
            patch("vspeech.main.configure_logger"),
            patch("vspeech.main.telemetry.configure"),
            patch("vspeech.main.logger") as mock_logger,
        ):
            assert cmd.callback is not None
            with config_file.open("rb") as opened:
                with pytest.raises(SystemExit) as exc_info:
                    cmd.callback(config_file=opened)
    finally:
        asyncio.set_event_loop(None)

    assert exc_info.value.code == 0
    mock_logger.exception.assert_not_called()
    mock_logger.error.assert_not_called()
    mock_logger.info.assert_called()


def test_the_entry_point_requires_a_config_file():
    """`python -m vspeech` with no --config must fail as a usage error (ADR-0066).

    Run as a real process on purpose: click enforces `required=True` inside
    `main()`, which the callback-level test above bypasses entirely.
    """
    result = subprocess.run(
        [sys.executable, "-m", "vspeech"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )

    assert result.returncode == 2, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "--config" in result.stderr


@pytest.mark.parametrize(
    ("body", "expected_in_output"),
    [
        pytest.param("listen_prot = 8080\n", "listen_prot", id="unknown-top-level-key"),
        pytest.param('listen_port = "nope"\n', "listen_port", id="wrong-type"),
        pytest.param("listen_port =\n", "設定ファイル", id="malformed-toml"),
        pytest.param(
            '[stream_vc]\ninput_latency = "lowest"\n',
            "input_latency",
            id="stream-vc-bad-latency",
        ),
    ],
)
def test_a_bad_config_file_is_reported_not_dumped_as_a_traceback(
    tmp_path, body, expected_in_output
):
    """A malformed --config must fail like preflight does, not like a crash (ADR-0068).

    The file has to be parsed and validated before `preflight()` can run on it, so
    those failures used to escape as a raw pydantic/TOML traceback — ADR-0038 says
    preflight is the one place config problems surface, and a stack dump is not that.
    Run as a real process: the formatting happens on the way out of `cmd()`.
    """
    config_file = tmp_path / "config.toml"
    config_file.write_text(body, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vspeech", "--config", str(config_file)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "Traceback" not in output, output
    assert "起動中止" in output, output
    assert expected_in_output in output, output
