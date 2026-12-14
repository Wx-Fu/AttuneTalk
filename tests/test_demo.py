"""Check published media references and local video seeking responses."""

import io
import json
from email.message import Message
from pathlib import Path

import pytest

from scripts.serve_demo import VideoHandler


def test_gallery_references_are_complete_and_portable():
    root = Path(__file__).resolve().parents[1] / "demo"
    manifest = json.loads((root / "data.json").read_text())
    method_ids = {method["id"] for method in manifest["methods"]}
    assert len(method_ids) == 7
    assert len(manifest["samples"]) == 8
    for sample in manifest["samples"]:
        assert set(sample["videos"]) == method_ids | {"gt"}
        for name in [sample["poster"], *sample["videos"].values()]:
            assert not Path(name).is_absolute()
            assert (root / name).resolve().is_relative_to(root)
            assert (root / name).stat().st_size > 0


@pytest.mark.parametrize(
    "range_header, expected, content_range",
    [
        ("bytes=2-5", b"2345", "bytes 2-5/10"),
        ("bytes=7-", b"789", "bytes 7-9/10"),
        ("bytes=-3", b"789", "bytes 7-9/10"),
        ("bytes=8-999", b"89", "bytes 8-9/10"),
    ],
)
def test_video_range_bytes(tmp_path, range_header, expected, content_range):
    handler, status, headers = make_handler(tmp_path, range_header)
    stream = handler.send_head()
    with stream:
        output = io.BytesIO()
        handler.copyfile(stream, output)
    assert status == [206]
    assert headers["Content-Range"] == content_range
    assert int(headers["Content-Length"]) == len(expected)
    assert output.getvalue() == expected


@pytest.mark.parametrize("range_header", ["bytes=20-", "bytes=5-2", "bytes=-0"])
def test_invalid_video_range(tmp_path, range_header):
    handler, status, headers = make_handler(tmp_path, range_header)
    assert handler.send_head() is None
    assert status == [416]
    assert headers["Content-Range"] == "bytes */10"
    assert headers["Content-Length"] == "0"


def make_handler(tmp_path, range_header):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"0123456789")
    handler = object.__new__(VideoHandler)
    handler.path = "/video.mp4"
    handler.headers = Message()
    handler.headers["Range"] = range_header
    handler.translate_path = lambda _: str(media)
    handler.guess_type = lambda _: "video/mp4"
    status, headers = [], {}
    handler.send_response = status.append
    handler.send_header = headers.__setitem__
    handler.end_headers = lambda: None
    return handler, status, headers
