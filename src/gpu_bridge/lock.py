"""A lock file held by the one process that executes jobs. The OS releases it if that process dies."""

from __future__ import annotations

import sys
from pathlib import Path


class ProcessLock:
    def __init__(self, path: Path):
        self.path = path
        self._file = None

    def acquire(self) -> bool:
        if self._file:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._file = f
        return True

    def release(self) -> None:
        if self._file:
            self._file.close()
            self._file = None

    def held(self) -> bool:
        """True when some worker runs, in this process or another."""
        probe = ProcessLock(self.path)
        if probe.acquire():
            probe.release()
            return False
        return True
