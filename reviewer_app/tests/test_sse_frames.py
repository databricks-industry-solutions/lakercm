"""services/sse_frames.py: SSE frames, split without changing a byte.

The AG-UI proxy forwards the agent's stream frame by frame and reads each one
on the side, so the splitter must (1) give back exactly the bytes it was fed,
however they were chunked, (2) end a frame at every blank line under any of
SSE's line endings (CRLF, LF, CR, and a CRLF split across chunks), and (3)
read a frame's data by the spec: `data:` with or without its space, several
data lines joined by a newline, comments and other fields ignored.

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_sse_frames.py
"""

from __future__ import annotations

import importlib
import os
import random
import sys
import unittest

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_ISOLATION = IsolatedModules()
sse = None


def setUpModule():
    global sse
    _ISOLATION.start(fresh=("services.sse_frames",))
    sse = importlib.import_module("services.sse_frames")


def tearDownModule():
    _ISOLATION.stop()


def split(data: bytes, sizes) -> tuple[list[bytes], bytes]:
    """Feed `data` in chunks of the given sizes; every frame, then the rest."""
    s = sse.FrameSplitter()
    frames: list[bytes] = []
    i = 0
    for n in sizes:
        frames += s.feed(data[i : i + n])
        i += n
    frames += s.feed(data[i:])
    done, rest = s.close()
    return frames + done, rest


SAMPLES = [
    b'data: {"type":"RUN_STARTED"}\n\ndata: {"type":"RUN_FINISHED"}\n\n',
    b'data: {"a":1}\r\n\r\ndata: {"b":2}\r\n\r\n',
    b'data: {"a":1}\r\rdata: {"b":2}\r\r',
    b"data: x\r\n\ndata: y\n\r\ndata: z\r\r\n",  # mixed endings
    b": keepalive\n\nid: 7\nevent: message\ndata: {}\n\n",
    b'data: {"a":\ndata: 1}\n\ndata: tail without a blank line',
    b"\n\n\r\n",  # blank lines only
    b"",
]


class TestFrameSplitter(unittest.TestCase):
    def test_every_chunking_gives_back_the_exact_bytes(self):
        rng = random.Random(20261120)
        for data in SAMPLES:
            for _ in range(200):
                sizes = [rng.randint(0, 4) for _ in range(len(data))]
                with self.subTest(data=data, sizes=sizes[:8]):
                    frames, rest = split(data, sizes)
                    self.assertEqual(b"".join(frames) + rest, data)

    def test_frames_end_at_each_blank_line_whatever_the_line_ending(self):
        cases = {
            b"data: a\n\ndata: b\n\n": [b"data: a\n\n", b"data: b\n\n"],
            b"data: a\r\n\r\ndata: b\r\n\r\n": [b"data: a\r\n\r\n", b"data: b\r\n\r\n"],
            b"data: a\r\rdata: b\r\r": [b"data: a\r\r", b"data: b\r\r"],
            b"data: a\r\n\ndata: b\n\r\n": [b"data: a\r\n\n", b"data: b\n\r\n"],
        }
        for data, expected in cases.items():
            with self.subTest(data=data):
                frames, rest = split(data, [len(data)])
                self.assertEqual(frames, expected)
                self.assertEqual(rest, b"")

    def test_a_crlf_split_across_chunks_is_one_line_ending(self):
        data = b"data: a\r\n\r\ndata: b\r\n\r\n"
        for cut in range(1, len(data)):
            with self.subTest(cut=cut):
                frames, rest = split(data, [cut])
                self.assertEqual(frames, [b"data: a\r\n\r\n", b"data: b\r\n\r\n"])
                self.assertEqual(rest, b"")

    def test_a_cr_at_the_end_of_a_chunk_waits_for_the_next(self):
        s = sse.FrameSplitter()
        self.assertEqual(s.feed(b"data: a\r\n\r"), [])  # CR or CRLF? not yet known
        self.assertEqual(s.feed(b"\n"), [b"data: a\r\n\r\n"])

    def test_a_final_cr_completes_the_frame_at_the_end(self):
        s = sse.FrameSplitter()
        self.assertEqual(s.feed(b"data: a\r\r"), [])
        self.assertEqual(s.close(), ([b"data: a\r\r"], b""))

    def test_an_unterminated_tail_is_the_rest(self):
        s = sse.FrameSplitter()
        self.assertEqual(s.feed(b"data: a\n\ndata: b\n"), [b"data: a\n\n"])
        self.assertEqual(s.close(), ([], b"data: b\n"))


class TestParseEvent(unittest.TestCase):
    def test_data_with_or_without_the_space(self):
        self.assertEqual(sse.parse_event(b'data: {"a": 1}\n\n'), {"a": 1})
        self.assertEqual(sse.parse_event(b'data:{"a": 1}\n\n'), {"a": 1})
        # Only one space is the separator; the rest is data.
        self.assertEqual(sse.frame_data(b"data:  x\n\n"), " x")

    def test_several_data_lines_join_with_a_newline(self):
        frame = b'data: {"type":\r\ndata: "RUN_STARTED"}\r\n\r\n'
        self.assertEqual(sse.frame_data(frame), '{"type":\n"RUN_STARTED"}')
        self.assertEqual(sse.parse_event(frame), {"type": "RUN_STARTED"})

    def test_comments_and_other_fields_are_not_data(self):
        frame = b': hi\nid: 3\nevent: message\nretry: 10\ndata: {"a": 1}\n\n'
        self.assertEqual(sse.parse_event(frame), {"a": 1})

    def test_a_frame_without_data_is_no_event(self):
        for frame in (b": keepalive\n\n", b"id: 3\n\n", b"\n", b"event: x\n\n"):
            with self.subTest(frame=frame):
                self.assertIs(sse.parse_event(frame), sse.NO_EVENT)

    def test_data_that_is_not_json_is_none(self):
        self.assertIsNone(sse.parse_event(b"data: {nope\n\n"))
        # A bare `data` field is empty data, which isn't JSON either.
        self.assertIsNone(sse.parse_event(b"data\n\n"))

    def test_a_leading_byte_order_mark_is_dropped(self):
        self.assertEqual(sse.parse_event(b'\xef\xbb\xbfdata: {"a": 1}\n\n'), {"a": 1})

    def test_invalid_utf8_does_not_raise(self):
        self.assertIsNone(sse.parse_event(b"data: \xff\xfe\n\n"))


if __name__ == "__main__":
    unittest.main()
