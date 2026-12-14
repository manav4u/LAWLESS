from __future__ import annotations


import argparse
import os
import signal
import subprocess
import sys
import time




class UTCDeadline:
    def __init__(self, deadline_epoch):
        self.deadline_epoch = float(deadline_epoch)
        if self.deadline_epoch <= 0:
            raise ValueError("invalid UTC deadline")


    def check(self):
        if time.time() >= self.deadline_epoch:
            from lawless.optimization.pilot_adapter import PilotTimeout
            raise PilotTimeout("UTC wall-clock deadline exceeded")

def process_start_token(pid):
    path = f"/proc/{int(pid)}/stat"
    try:
        data = open(path, encoding="utf-8").read()
        fields = data[data.rfind(")") + 2:].split()
        return fields[19]
    except (OSError, IndexError, ValueError):
        return None




def process_alive(pid, expected_start):
    actual = process_start_token(pid)
    return actual is not None and actual == expected_start

def watch_deadline(pid, expected_start, deadline_epoch,
                   poll_seconds=1.0, grace_seconds=30.0):
    while time.time() < float(deadline_epoch):
        if not process_alive(pid, expected_start):
            return "exited"
        time.sleep(poll_seconds)


    if not process_alive(pid, expected_start):
        return "exited"
    # The process can exit between the check above and the signal, so a
    # vanished pid is reported the same way as any other exit instead of
    # raising ProcessLookupError out of the watchdog.
    try:
        os.kill(pid, signal.SIGUSR1)
    except ProcessLookupError:
        return "exited"
    grace_end = time.monotonic() + float(grace_seconds)

    while time.monotonic() < grace_end:
        if not process_alive(pid, expected_start):
            return "graceful_exit"
        time.sleep(poll_seconds)


    if process_alive(pid, expected_start):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return "graceful_exit"
        return "terminated_after_grace"
    return "graceful_exit"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--start-token", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--grace-seconds", type=float, default=30.0)
    args = parser.parse_args()
    result = watch_deadline(
        args.pid, args.start_token, args.deadline_epoch,
        grace_seconds=args.grace_seconds,
    )
    print(result)




if __name__ == "__main__":
    main()
