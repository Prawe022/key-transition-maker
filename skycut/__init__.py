"""钥匙转场制作 - 从城市照片生成钥匙锁芯转场。"""

from __future__ import annotations

import os
import sys


def _prefer_windows_system_icu() -> None:
    """Prevent an unrelated Conda ICU on PATH from shadowing Windows ICU."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        system32 = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32")
        # Qt 6 uses the Windows-provided ICU on supported Windows 10/11 builds.
        ctypes.WinDLL(os.path.join(system32, "icuuc.dll"))
        ctypes.WinDLL(os.path.join(system32, "icuin.dll"))
    except (OSError, AttributeError):
        pass


_prefer_windows_system_icu()

__version__ = "2.4.1"
