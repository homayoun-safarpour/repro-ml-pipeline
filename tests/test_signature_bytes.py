"""A saved signature uses the same UTF-8 LF bytes on every platform."""

from repro_ml_pipeline.signature import load_signature, write_signature


def test_saved_signature_has_exact_utf8_lf_bytes(tmp_path):
    path = tmp_path / "pin.json"
    digest = "a" * 64
    meta = {"seed": 42, "label": "caf\u00e9"}
    write_signature(path, digest, meta)
    expected = (
        b'{\n  "signature": "' + b"a" * 64
        + b'",\n  "meta": {\n    "seed": 42,\n    "label": "caf\\u00e9"\n  }\n}\n'
    )
    assert path.read_bytes() == expected
    assert b"\r\n" not in path.read_bytes()
    assert load_signature(path) == {"signature": digest, "meta": meta}
