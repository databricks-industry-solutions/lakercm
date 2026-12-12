"""Server-Sent Events, split into complete frames without changing a byte.

The AG-UI proxy (routes/chat.py) forwards the agent's SSE stream to the browser
and reads it on the side: for the turn it persists, and to put one
conversation_durability event right after RUN_STARTED. Both need whole events,
and the forwarded stream must stay byte for byte what the agent sent.

`FrameSplitter` cuts the byte stream at the blank lines that end SSE events.
Each frame keeps its original bytes, line endings included, so joining every
frame and the remainder reproduces the input exactly. Line endings follow the
SSE spec (CRLF, LF or CR), including a CR at the end of one chunk whose LF
arrives in the next.

`parse_event` reads one frame by the spec's rules: `data:` with or without the
single leading space, several `data` lines joined by "\\n", comment lines
(":") and other fields ignored, and a leading byte-order mark dropped.

Reference: https://html.spec.whatwg.org/multipage/server-sent-events.html
"""

from __future__ import annotations

import json
import re

_CR = 0x0D
_LF = 0x0A
_BOM = "﻿"
_LINE_BREAK = re.compile(r"\r\n|\r|\n")

# What parse_event returns for a frame with no `data` field, which a browser
# never dispatches (comments, a lone `id:` or `retry:`, stray blank lines).
NO_EVENT = object()


class FrameSplitter:
    """Feed it bytes; it hands back each complete frame's exact bytes."""

    def __init__(self) -> None:
        self._buf = bytearray()  # bytes not yet split into lines
        self._frame = bytearray()  # the lines of the frame in progress

    def feed(self, chunk: bytes) -> list[bytes]:
        """The frames that `chunk` completes, in order."""
        self._buf += chunk
        return self._split(final=False)

    def close(self) -> tuple[list[bytes], bytes]:
        """At the end of the stream: frames completed now, then the unterminated
        rest (bytes after the last blank line, which a browser drops)."""
        frames = self._split(final=True)
        rest = bytes(self._frame) + bytes(self._buf)
        self._frame.clear()
        self._buf.clear()
        return frames, rest

    def _split(self, *, final: bool) -> list[bytes]:
        frames: list[bytes] = []
        buf = self._buf
        n = len(buf)
        start = 0
        while start < n:
            i = _next_line_break(buf, start)
            if i < 0:
                break
            if buf[i] == _CR:
                if i + 1 < n:
                    end = i + 2 if buf[i + 1] == _LF else i + 1
                elif final:
                    end = i + 1
                else:
                    break  # CR ends this chunk: CRLF or CR, decided by the next
            else:
                end = i + 1
            self._frame += buf[start:end]
            if i == start:  # an empty line: the frame is complete
                frames.append(bytes(self._frame))
                self._frame.clear()
            start = end
        del buf[:start]
        return frames


def _next_line_break(buf: bytearray, start: int) -> int:
    cr = buf.find(b"\r", start)
    lf = buf.find(b"\n", start)
    if cr < 0:
        return lf
    if lf < 0:
        return cr
    return min(cr, lf)


def frame_data(frame: bytes) -> str | None:
    """The frame's data (its `data` lines joined by "\\n"), or None if it has
    no `data` field."""
    text = frame.decode("utf-8", errors="replace")
    if text.startswith(_BOM):
        text = text[1:]
    data: list[str] = []
    for line in _LINE_BREAK.split(text):
        if not line or line.startswith(":"):
            continue
        field, colon, value = line.partition(":")
        if colon and value.startswith(" "):
            value = value[1:]
        if field == "data":
            data.append(value)
    return "\n".join(data) if data else None


def parse_event(frame: bytes) -> object:
    """The frame's data as JSON. NO_EVENT if it has no data; None if the data
    isn't JSON."""
    data = frame_data(frame)
    if data is None:
        return NO_EVENT
    try:
        return json.loads(data)
    except ValueError:
        return None
