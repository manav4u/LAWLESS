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
