"""Keep persistent accelerator workers bounded by their owning process."""

from __future__ import annotations

import os
import threading
import time


def start_parent_watchdog(parent_pid: int, poll_interval_s: float = 0.25) -> None:
    """Exit immediately after the process that launched this worker disappears.

    The Web process can also own forked matcher processes.  Those processes may
    inherit copies of the worker's stdin pipe, so EOF alone is not a reliable
    lifetime signal.  Checking the direct parent prevents an orphaned CUDA/RKNN
    runtime from surviving a Web restart and consuming a second device context.
    """
    expected_parent = int(parent_pid)
    if expected_parent <= 1:
        return

    def watch() -> None:
        while True:
            if os.getppid() != expected_parent:
                os._exit(0)
            time.sleep(max(0.05, float(poll_interval_s)))

    threading.Thread(
        target=watch,
        name="part-pose-parent-watchdog",
        daemon=True,
    ).start()
