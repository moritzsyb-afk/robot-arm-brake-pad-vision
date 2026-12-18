#!/usr/bin/env python3
"""Use Linux PDEATHSIG when available. Mac workers watch their parent PID."""

from __future__ import annotations

import ctypes
import os
import signal
import sys


PR_SET_PDEATHSIG = 1


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: parent_bound_exec.py PARENT_PID COMMAND [ARG ...]")
    expected_parent = int(sys.argv[1])
    command = sys.argv[2:]
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    # The parent could have disappeared between Popen/fork and prctl.
    if os.getppid() != expected_parent:
        raise SystemExit(0)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
