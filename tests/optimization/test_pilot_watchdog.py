import os
import time

import pytest

from lawless.optimization.pilot_watchdog import (
    UTCDeadline,
    process_alive,
    process_start_token,
)


def test_deadline_accepts_future_epoch():
    deadline = UTCDeadline(time.time() + 60)
    deadline.check()


def test_deadline_expires():
    deadline = UTCDeadline(time.time() - 1)
    with pytest.raises(TimeoutError):
        deadline.check()


def test_current_process_start_token():
    token = process_start_token(os.getpid())
    assert isinstance(token, str)
    assert token


def test_current_process_alive_with_start_token():
    token = process_start_token(os.getpid())
    assert process_alive(os.getpid(), token)


def test_nonexistent_process_is_not_alive():
    pid = 99999999
    token = "nonexistent-start-token"
    assert not process_alive(pid, token)


def test_wrong_start_token_does_not_match():
    pid = os.getpid()
    token = process_start_token(pid)
    assert token
    assert not process_alive(pid, "deliberately-wrong-token")


def test_deadline_does_not_reset():
    expiry = time.time() - 1
    deadline = UTCDeadline(expiry)
    with pytest.raises(TimeoutError):
        deadline.check()
    with pytest.raises(TimeoutError):
        deadline.check()


def test_watch_deadline_reports_exit_when_process_vanishes_before_the_signal(monkeypatch):
    """A process that exits between the alive check and the signal is an exit.

    os.kill raises ProcessLookupError for a pid that no longer exists, which
    used to escape watch_deadline as a traceback instead of a result.
    """
    import lawless.optimization.pilot_watchdog as watchdog

    monkeypatch.setattr(watchdog, "process_alive", lambda pid, token: True)

    result = watchdog.watch_deadline(
        99999999,
        "gone",
        time.time() - 1,
        poll_seconds=0.001,
        grace_seconds=0.001,
    )

    assert result == "exited"


def test_watch_deadline_reports_graceful_exit_when_process_vanishes_before_sigterm(monkeypatch):
    import signal as signal_module

    import lawless.optimization.pilot_watchdog as watchdog

    monkeypatch.setattr(watchdog, "process_alive", lambda pid, token: True)
    calls = []

    def fake_kill(pid, sig):
        calls.append(sig)
        if sig == signal_module.SIGTERM:
            raise ProcessLookupError(pid)

    monkeypatch.setattr(watchdog.os, "kill", fake_kill)

    result = watchdog.watch_deadline(
        424242,
        "token",
        time.time() - 1,
        poll_seconds=0.001,
        grace_seconds=0.001,
    )

    assert calls == [signal_module.SIGUSR1, signal_module.SIGTERM]
    assert result == "graceful_exit"
