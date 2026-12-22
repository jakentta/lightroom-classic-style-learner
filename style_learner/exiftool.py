"""Talks to one ExifTool that stays open, which is much faster than starting it
for every photo. Only reads."""

from __future__ import annotations

import base64
import ctypes
import json
import subprocess
import threading
from ctypes import wintypes

from .check_setup import find_exiftool

TIMEOUT = 120  # seconds for one photo
CHARSET = ("-charset", "filename=utf8")
# Every tag, also unknown ones, both as text and as plain numbers (-l). With -G1:4
# each copy of a repeated tag gets its own name, so none is lost.
EVERYTHING = ("-json", "-l", "-a", "-u", "-G1:4", "-struct")
# Correction data that DNG files carry as raw bytes. Without the # ExifTool gives
# only the names of the corrections, not the numbers in them.
OPCODES = ("-json", "-b", "-a", "-G1:4", "-OpcodeList1#", "-OpcodeList2#", "-OpcodeList3#")


class ExifToolError(Exception):
    pass


class _Limits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD), ("min_set", ctypes.c_size_t), ("max_set", ctypes.c_size_t),
        ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
        ("io", ctypes.c_ulonglong * 6), ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t),
        ("peak_job", ctypes.c_size_t),
    ]


def end_together(process: subprocess.Popen):
    """Tells Windows to close this program when ours ends, even if ours is killed.

    ExifTool would otherwise wait for work for ever. Returns a handle to keep.
    """
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.SetInformationJobObject.argtypes = (
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        job = kernel.CreateJobObjectW(None, None)
        limits = _Limits(flags=0x2000)  # close everything in the job with its last handle
        kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        kernel.AssignProcessToJobObject(job, int(process._handle))
        return job
    except (AttributeError, OSError):
        return None


class ExifTool:
    def __init__(self, path: str | None = None):
        self._path = path or find_exiftool()
        self._process: subprocess.Popen | None = None
        self._job = None
        self._count = 0

    def _start(self) -> subprocess.Popen:
        if self._process is None or self._process.poll() is not None:
            self.close()
            if not self._path:
                raise ExifToolError("ExifTool is not installed")
            self._process = subprocess.Popen(
                [self._path, "-stay_open", "True", "-@", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # Ctrl+C must reach our own program first, not ExifTool.
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            self._job = end_together(self._process)
        return self._process

    def run(self, *arguments: str) -> bytes:
        if any("\n" in argument or "\r" in argument for argument in arguments):
            raise ExifToolError("a file name holds a line break")
        process = self._start()
        self._count += 1
        end = f"{{ready{self._count}}}".encode()
        request = "\n".join([*arguments, f"-execute{self._count}"]) + "\n"
        timer = threading.Timer(TIMEOUT, process.kill)
        timer.start()
        try:
            process.stdin.write(request.encode("utf-8"))
            process.stdin.flush()
            answer = []
            while True:
                line = process.stdout.readline()
                if not line:
                    raise ExifToolError("ExifTool stopped")
                if line.strip() == end:
                    return b"".join(answer)
                answer.append(line)
        except OSError as error:
            raise ExifToolError(str(error)) from None
        finally:
            timer.cancel()

    def _json(self, *arguments: str) -> dict:
        answer = self.run(*arguments)
        try:
            return json.loads(answer.decode("utf-8", "replace"))[0]
        except (ValueError, IndexError, KeyError):
            raise ExifToolError("ExifTool could not read the file") from None

    def everything(self, path: str) -> dict:
        return self._json(*EVERYTHING, *CHARSET, path)

    def opcodes(self, path: str) -> dict[str, bytes]:
        found = self._json(*OPCODES, *CHARSET, path)
        return {
            key: base64.b64decode(value[7:])
            for key, value in found.items()
            if isinstance(value, str) and value.startswith("base64:")
        }

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.write(b"-stay_open\nFalse\n")
            process.stdin.flush()
            process.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        for pipe in (process.stdin, process.stdout):
            try:
                pipe.close()
            except OSError:
                pass  # what was still waiting in it is of no use any more


def values(dump: dict, name: str) -> list[str]:
    """Every value of a tag, whichever part of the file it came from."""
    found = []
    for key, entry in dump.items():
        if key.rpartition(":")[2] == name:
            value = entry.get("val") if isinstance(entry, dict) else entry
            if value not in (None, ""):
                found.append(str(value))
    return found


def value(dump: dict, *names: str) -> str:
    """The first of these tags that has a value."""
    for name in names:
        found = values(dump, name)
        if found:
            return found[0]
    return ""


def plain_number(dump: dict, name: str) -> float | None:
    for key, entry in dump.items():
        if key.rpartition(":")[2] == name:
            raw = entry.get("num", entry.get("val")) if isinstance(entry, dict) else entry
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
    return None
