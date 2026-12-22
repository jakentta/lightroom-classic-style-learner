"""Reads the text Lightroom stores edit settings in.

The text looks like   s = { Exposure2012 = 1.18, WhiteBalance = "As Shot" }
and tables can sit inside tables. Nothing in it is ever run as a program.
"""

from __future__ import annotations

import re
import zlib

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<mark>[{}=,;\[\]])
      | (?P<number>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
      | (?P<text>"[^"\\]*(?:\\.[^"\\]*)*")
      | (?P<word>[A-Za-z_]\w*)
      | (?P<end>\Z)
    )""",
    re.VERBOSE | re.DOTALL,
)
_ESCAPE = re.compile(r"\\(\d{1,3}|.)", re.DOTALL)
_LETTERS = {"n": "\n", "r": "\r", "t": "\t", "a": "\a", "b": "\b", "f": "\f", "v": "\v"}
_WORDS = {"true": True, "false": False, "nil": None}


class SettingsError(ValueError):
    """The text is not in the form Lightroom writes."""


def _unescape(match: re.Match) -> str:
    code = match.group(1)
    if code.isdigit():
        return chr(int(code))
    return _LETTERS.get(code, code)


class _Reader:
    def __init__(self, text: str):
        self.text = text
        self.position = 0
        self.step()

    def step(self) -> None:
        match = _TOKEN.match(self.text, self.position)
        if match is None:
            raise SettingsError(f"unexpected character at position {self.position}")
        self.kind = match.lastgroup
        self.value = match.group(self.kind)
        self.position = match.end()

    def take(self, mark: str) -> None:
        if self.kind != "mark" or self.value != mark:
            raise SettingsError(f"expected {mark} before position {self.position}")
        self.step()

    def at(self, mark: str) -> bool:
        return self.kind == "mark" and self.value == mark

    def read_value(self):
        kind, value = self.kind, self.value
        if self.at("{"):
            return self.read_table()
        if kind == "number":
            result = float(value) if re.search(r"[.eE]", value) else int(value)
        elif kind == "text":
            inner = value[1:-1]
            result = _ESCAPE.sub(_unescape, inner) if "\\" in inner else inner
        elif kind == "word" and value in _WORDS:
            result = _WORDS[value]
        else:
            raise SettingsError(f"unexpected {value!r} before position {self.position}")
        self.step()
        return result

    def read_table(self):
        self.take("{")
        named: dict = {}
        ordered: list = []
        while not self.at("}"):
            if self.kind == "word" and self.value not in _WORDS:
                key = self.value
                self.step()
                self.take("=")
                named[key] = self.read_value()
            elif self.at("["):
                self.step()
                key = self.read_value()
                self.take("]")
                self.take("=")
                named[key] = self.read_value()
            else:
                ordered.append(self.read_value())
            if self.at(",") or self.at(";"):
                self.step()
            elif not self.at("}"):
                raise SettingsError(f"expected , before position {self.position}")
        self.take("}")
        if not named:
            return ordered
        # A table with both kinds: number the ordered part from 1, as Lua does.
        named.update(enumerate(ordered, 1))
        return named


def parse(text: str) -> dict:
    """Settings text to a dict. Empty text gives an empty dict."""
    if not text or not text.strip():
        return {}
    reader = _Reader(text)
    if reader.kind == "word":  # the "s =" at the start
        reader.step()
        reader.take("=")
    result = reader.read_table()
    if reader.kind != "end":
        raise SettingsError(f"something follows the table at {reader.position}")
    return result if isinstance(result, dict) else {}


def unpack(blob: bytes | str | None) -> str:
    """History steps are stored compressed: 4 bytes of length, then the data."""
    if not blob:
        return ""
    if isinstance(blob, str):
        return blob
    data = zlib.decompress(blob[4:])
    if len(data) != int.from_bytes(blob[:4], "big"):
        raise SettingsError("a compressed step has the wrong length")
    return data.decode("utf-8")
