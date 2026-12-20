import ctypes
import sys
from dataclasses import dataclass


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("byte_counts", ctypes.c_uint64 * 7),
    ]


def memory_load_percent() -> int | None:
    """Return physical memory in use on Windows, or None if unavailable."""
    if sys.platform != "win32":
        return None
    status = _MemoryStatusEx(length=ctypes.sizeof(_MemoryStatusEx))
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.load
    except (AttributeError, OSError):
        pass
    return None


@dataclass
class PreviewSchedule:
    _recovery_ticks: int = 0

    def should_skip(self, lag_seconds: float, memory_percent: int | None) -> bool:
        """Suppress preview dispatch under pressure until three healthy ticks."""
        if lag_seconds >= 1.0 or (memory_percent is not None and memory_percent >= 90):
            self._recovery_ticks = 3
        elif self._recovery_ticks:
            if lag_seconds <= 0.25 and (memory_percent is None or memory_percent <= 80):
                self._recovery_ticks -= 1
            else:
                self._recovery_ticks = 3
        return self._recovery_ticks > 0
