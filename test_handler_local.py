"""
Local smoke test for handler.py's pure helpers.

Runs anywhere with a bare Python 3 - NO model download, NO torch, NO
runpod SDK, NO GPU. It proves the contract logic the worker relies on:
input validation, base64 handling, audio-format sniffing, duration math,
result shapes, and that merely importing handler.py does NOT load a model
(model loading is guarded behind BK_WORKER=1 / the runpod entrypoint).

Run:  python3 test_handler_local.py
"""

import base64
import os
import sys

# The model must stay unloaded for this test: make sure the worker flag
# is NOT set before importing the handler.
os.environ.pop("BK_WORKER", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import handler  # noqa: E402

PASSED = []


def check(name, fn):
    fn()
    PASSED.append(name)
    print(f"  PASS  {name}")


def expect_input_error(fn, needle=""):
    try:
        fn()
    except handler.InputError as exc:
        assert needle.lower() in str(exc).lower(), f"error {exc!r} lacks {needle!r}"
        return
    raise AssertionError("expected InputError, none raised")


# --- import guard -----------------------------------------------------------

def t_no_model_loaded_on_import():
    assert handler.MODEL is None, "importing handler.py loaded a model!"


# --- validate_input ----------------------------------------------------------

def t_validate_minimal_preset():
    out = handler.validate_input({"text": "Hello world."})
    assert out == {"text": "Hello world.", "mode": "preset", "ref_audio_base64": None}


def t_validate_clone_ok_and_case_insensitive():
    out = handler.validate_input(
        {"text": "Hi.", "mode": "CLONE", "ref_audio_base64": "QUJD"}
    )
    assert out["mode"] == "clone" and out["ref_audio_base64"] == "QUJD"


def t_validate_ignored_fields_accepted():
    # speaker / language / ref_text are part of the contract surface:
    # accepted, and they change nothing.
    out = handler.validate_input(
        {
            "text": "Hello.",
            "speaker": "ryan",
            "language": "Urdu",
            "ref_text": "some transcript",
        }
    )
    assert out["mode"] == "preset"


def t_validate_rejects_bad_inputs():
    expect_input_error(lambda: handler.validate_input(None), "object")
    expect_input_error(lambda: handler.validate_input({}), "text")
    expect_input_error(lambda: handler.validate_input({"text": "   "}), "text")
    expect_input_error(lambda: handler.validate_input({"text": 42}), "text")
    expect_input_error(
        lambda: handler.validate_input({"text": "Hi.", "mode": "loud"}), "mode"
    )
    expect_input_error(
        lambda: handler.validate_input({"text": "Hi.", "mode": "clone"}),
        "ref_audio_base64",
    )
    expect_input_error(
        lambda: handler.validate_input(
            {"text": "Hi.", "mode": "clone", "ref_audio_base64": "  "}
        ),
        "ref_audio_base64",
    )


# --- base64 + format sniffing -------------------------------------------------

def t_base64_roundtrip_and_rejects():
    raw = b"RIFF\x24\x00\x00\x00WAVEfmt fake-audio-bytes"
    b64 = base64.b64encode(raw).decode("ascii")
    assert handler.decode_base64_audio(b64) == raw
    expect_input_error(lambda: handler.decode_base64_audio("!!!not-base64!!!"), "base64")
    expect_input_error(lambda: handler.decode_base64_audio(""), "zero bytes")


def t_detect_audio_suffix():
    assert handler.detect_audio_suffix(b"RIFF\x00\x00\x00\x00WAVE") == ".wav"
    assert handler.detect_audio_suffix(b"ID3\x04\x00\x00") == ".mp3"
    assert handler.detect_audio_suffix(b"\xff\xfb\x90\x00") == ".mp3"
    assert handler.detect_audio_suffix(b"fLaC\x00\x00") == ".flac"
    assert handler.detect_audio_suffix(b"OggS\x00\x02") == ".ogg"
    assert handler.detect_audio_suffix(b"\x00\x01\x02\x03") == ".wav"  # default


# --- duration math -------------------------------------------------------------

def t_duration_seconds():
    assert handler.duration_seconds(24000, 24000) == 1.0
    assert handler.duration_seconds(12000, 24000) == 0.5
    assert handler.duration_seconds(44100, 44100) == 1.0
    assert handler.duration_seconds(0, 24000) == 0.0
    for bad in ((100, 0), (100, -1), (-5, 24000)):
        try:
            handler.duration_seconds(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"duration_seconds{bad} should raise")


# --- result shapes ---------------------------------------------------------------

def t_result_shapes():
    ok = handler.make_success("QUJD", 1.5, 0.25, "clone")
    assert ok == {
        "success": True,
        "audio_base64": "QUJD",
        "duration_seconds": 1.5,
        "processing_time_seconds": 0.25,
        "mode": "clone",
    }
    err = handler.make_error("boom")
    assert err == {"success": False, "error": "boom"}


# --- handler() end-to-end on validation failures (no model needed) ---------------

def t_handler_rejects_before_generation():
    assert handler.handler({})["success"] is False
    assert handler.handler({"input": {}})["success"] is False
    out = handler.handler({"input": {"text": "Hi.", "mode": "clone"}})
    assert out["success"] is False and "ref_audio_base64" in out["error"]
    assert handler.MODEL is None, "a rejected job must not load the model"


if __name__ == "__main__":
    tests = [
        ("no model loaded on import", t_no_model_loaded_on_import),
        ("validate: minimal preset", t_validate_minimal_preset),
        ("validate: clone ok, mode case-insensitive", t_validate_clone_ok_and_case_insensitive),
        ("validate: speaker/language/ref_text accepted+ignored", t_validate_ignored_fields_accepted),
        ("validate: bad inputs rejected", t_validate_rejects_bad_inputs),
        ("base64 decode roundtrip + rejects", t_base64_roundtrip_and_rejects),
        ("audio suffix sniffing", t_detect_audio_suffix),
        ("duration math", t_duration_seconds),
        ("result shapes match contract", t_result_shapes),
        ("handler rejects bad jobs before generation", t_handler_rejects_before_generation),
    ]
    for name, fn in tests:
        check(name, fn)
    print(f"\nALL {len(PASSED)} SMOKE TESTS PASSED")
