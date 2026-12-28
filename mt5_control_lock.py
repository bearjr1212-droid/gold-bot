"""Exclusive per-terminal lock shared by the bridge and local dashboard."""
from __future__ import annotations

import os
from pathlib import Path


def acquire_terminal_lock(mt5_module):
    terminal = mt5_module.terminal_info()
    if terminal is None or not terminal.data_path:
        raise RuntimeError("cannot locate the MetaTrader data directory")
    lock_path = Path(terminal.data_path) / "MQL5" / "Files" / "GoldSwingControl.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError) as error:
        lock_file.close()
        raise RuntimeError("another GoldSwing control client already owns this terminal") from error
    return lock_file


def release_terminal_lock(lock_file):
    if lock_file is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        lock_file.close()
