"""A saved signature uses the same UTF-8 LF bytes on every platform.

CI runs on Linux, where text files are written with LF anyway. To make the
test fail on any OS if ``write_signature`` stops passing ``newline="\\n"``, the
tests below make the platform default newline CRLF, as it is on Windows.
"""

import builtins
import io
from pathlib import Path

import pytest

from repro_ml_pipeline.signature import load_signature, write_signature


def _crlf_default(mode, newline):
    # newline=None means "use the platform default"; make that default CRLF.
    if newline is None and "b" not in mode and any(c in mode for c in "wax+"):
        return "\r\n"
    return newline


def _with_crlf_default(real_open):
    # Path.open(self, mode, buffering, encoding, errors, newline) and
    # io.open(file, mode, buffering, encoding, errors, newline, ...) both put
    # newline fourth after the mode.
    def wrapped(first, mode="r", *args, **kwargs):
        args = list(args)
        if len(args) > 3:
            args[3] = _crlf_default(mode, args[3])
        else:
            kwargs["newline"] = _crlf_default(mode, kwargs.get("newline"))
        return real_open(first, mode, *args, **kwargs)

    return wrapped


@pytest.fixture
def crlf_platform(monkeypatch):
    # Path.open is patched too: on Python 3.10 pathlib holds its own
    # reference to io.open, so patching io.open alone does not reach it.
    monkeypatch.setattr(Path, "open", _with_crlf_default(Path.open))
    monkeypatch.setattr(io, "open", _with_crlf_default(io.open))
    monkeypatch.setattr(builtins, "open", _with_crlf_default(builtins.open))


def test_crlf_platform_fixture_turns_default_writes_into_crlf(tmp_path, crlf_platform):
    # Control: without an explicit newline, a text write under the fixture gets CRLF.
    path = tmp_path / "control.txt"
    path.write_text("a\nb\n", encoding="utf-8")
    assert path.read_bytes() == b"a\r\nb\r\n"


def test_saved_signature_has_exact_utf8_lf_bytes(tmp_path, crlf_platform):
    path = tmp_path / "pin.json"
    digest = "a" * 64
    meta = {"seed": 42, "label": "café"}
    write_signature(path, digest, meta)
    expected = (
        b'{\n  "signature": "' + b"a" * 64
        + b'",\n  "meta": {\n    "seed": 42,\n    "label": "caf\\u00e9"\n  }\n}\n'
    )
    data = path.read_bytes()
    assert b"\r" not in data
    assert data == expected
    assert load_signature(path) == {"signature": digest, "meta": meta}
