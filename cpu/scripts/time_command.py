"""Run a command, report wall time, and return the command's exit status."""

import argparse
import os
import subprocess
import time


def report(message):
    # A closed or unwritable diagnostics pipe must never replace the exit status.
    try:
        os.write(2, (message + "\n").encode())
    except OSError:
        pass


def read_clock():
    try:
        return time.monotonic_ns()
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command and its arguments")
    command = parser.parse_args().command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("supply a command after --")

    started = read_clock()
    try:
        result = subprocess.run(command, check=False)
    except FileNotFoundError:
        report("Timing wrapper could not find the command.")
        return 127
    except OSError as error:
        report(f"Timing wrapper could not start the command ({error.strerror}).")
        return 126
    except KeyboardInterrupt:
        return 130

    exit_code = result.returncode
    if exit_code < 0:
        exit_code = 128 - exit_code
    finished = read_clock()
    elapsed = "unavailable"
    if started is not None and finished is not None:
        elapsed = f"{(finished - started) / 1_000_000_000:.3f}"
    report(f"wall_seconds={elapsed} command_exit={exit_code}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
