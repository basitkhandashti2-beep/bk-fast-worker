"""
BK Fast Worker - RunPod Serverless TTS worker (Chatterbox edition).

Why this worker exists
----------------------
It replaces a public Qwen3-TTS worker whose fatal flaw was downloading
~7 GB of model weights from Hugging Face on every fresh worker's first
job (two separate 1.7B checkpoints - one for preset voices, one for
cloning). Here the model is small (Chatterbox-Turbo, 350M) and its
weights are BAKED INTO the Docker image at build time (see Dockerfile),
so a fresh worker loads them from its local disk and never downloads
anything at job time.

Engine: Chatterbox TTS by Resemble AI (MIT license), via the
`chatterbox-tts` pip package. ChatterboxTurboTTS is preferred (fastest,
1-step-style turbo decoder); ChatterboxTTS is the fallback if the turbo
class is ever unavailable. English only.

Job contract (RunPod queue-worker style: job["input"] -> dict)
--------------------------------------------------------------
Input:
    {
        "text":             str, required - what to speak.
        "mode":             "preset" | "clone", default "preset".
        "ref_audio_base64": str, required for mode="clone" - the voice
                            sample (wav/mp3/flac/ogg), base64-encoded.
        "ref_text":         str, accepted and IGNORED - Chatterbox
                            cloning needs no transcript (kept so callers
                            built for transcript-based engines still work).
        "language":         str, accepted - English only; any value is
                            treated as English.
        "speaker":          str, accepted and IGNORED - there are no
                            named preset speakers; "preset" always uses
                            Chatterbox's built-in default voice.
    }

Output (success):
    {
        "success": true,
        "audio_base64":          str, base64-encoded WAV (24 kHz).
        "duration_seconds":      float, from waveform length / sample rate.
        "processing_time_seconds": float, measured inside this handler.
        "mode":                  "preset" | "clone".
    }

Output (failure):
    {"success": false, "error": str}

Platform note: callers split long scripts into ~300-character parts and
send one job per part, so this worker intentionally does no chunking of
its own.
"""

import base64
import binascii
import io
import os
import tempfile
import time

# ---------------------------------------------------------------------------
# Model loading guard.
#
# The model is loaded exactly ONCE per worker process, at module scope,
# and only when this file is the worker entrypoint - signalled by
# BK_WORKER=1, which the Dockerfile sets. The Docker build's bake step
# instead calls load_model() explicitly. Importing this module anywhere
# else (the local smoke test, tooling) never downloads or loads weights.
# ---------------------------------------------------------------------------
_LOAD_AT_IMPORT = os.environ.get("BK_WORKER") == "1"

MODEL = None            # process-wide model singleton
_BUILTIN_CONDS = None   # the model's shipped default-voice conditionals
_MODEL_SR = 24000       # Chatterbox (Turbo and original) synthesize at 24 kHz


def _select_model_class():
    """Prefer ChatterboxTurboTTS; fall back to ChatterboxTTS.

    Verified against the real package (chatterbox-tts 0.1.7):
    `chatterbox.tts_turbo.ChatterboxTurboTTS` and
    `chatterbox.tts.ChatterboxTTS` both expose
    `from_pretrained(device=...)`, `.generate(text, audio_prompt_path=...)`
    and `.sr`.
    """
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        return ChatterboxTurboTTS
    except Exception:
        from chatterbox.tts import ChatterboxTTS

        return ChatterboxTTS


def load_model(device=None):
    """Load the model once and remember it process-wide. Returns the model.

    device defaults to BK_DEVICE, else "cuda" when available, else "cpu"
    (the Docker bake step passes "cpu" explicitly - build machines have
    no GPU; only the weights cache matters there).
    """
    global MODEL, _BUILTIN_CONDS, _MODEL_SR
    if MODEL is not None:
        return MODEL
    if device is None:
        device = os.environ.get("BK_DEVICE")
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cls = _select_model_class()
    MODEL = model_cls.from_pretrained(device=device)
    # Chatterbox keeps the *current* voice conditionals on the model
    # object, and a clone job overwrites them (prepare_conditionals()
    # assigns self.conds). Capture the built-in default voice now so a
    # later preset job can restore it - otherwise a preset job that runs
    # after a clone job would silently speak in the cloned voice.
    _BUILTIN_CONDS = getattr(MODEL, "conds", None)
    _MODEL_SR = int(getattr(MODEL, "sr", 24000) or 24000)
    return MODEL


# ---------------------------------------------------------------------------
# Pure helpers (stdlib only - unit-tested by test_handler_local.py without
# the model, torch, or the runpod SDK installed).
# ---------------------------------------------------------------------------


class InputError(ValueError):
    """The job input is invalid; the message is safe to return to callers."""


def validate_input(job_input):
    """Validate and normalize one job's input dict.

    Returns {"text": str, "mode": "preset"|"clone",
             "ref_audio_base64": str | None}.
    Raises InputError with a caller-safe message on any problem.
    `ref_text`, `language` and `speaker` are accepted and ignored by
    design (see the module docstring) - they are simply not read here.
    """
    if not isinstance(job_input, dict):
        raise InputError("job input must be an object with at least a 'text' field")
    text = job_input.get("text")
    if not isinstance(text, str) or not text.strip():
        raise InputError("'text' is required and must be a non-empty string")
    mode = job_input.get("mode", "preset")
    if not isinstance(mode, str):
        raise InputError("'mode' must be 'preset' or 'clone'")
    mode = mode.strip().lower()
    if mode not in ("preset", "clone"):
        raise InputError("'mode' must be 'preset' or 'clone'")
    ref_b64 = job_input.get("ref_audio_base64")
    if mode == "clone":
        if not isinstance(ref_b64, str) or not ref_b64.strip():
            raise InputError("'ref_audio_base64' is required for clone mode")
    else:
        ref_b64 = None
    return {"text": text, "mode": mode, "ref_audio_base64": ref_b64}


def decode_base64_audio(ref_b64):
    """Decode a base64 audio payload to raw bytes. Raises InputError."""
    try:
        data = base64.b64decode(ref_b64, validate=True)
    except (binascii.Error, ValueError):
        raise InputError("'ref_audio_base64' is not valid base64")
    if not data:
        raise InputError("'ref_audio_base64' decoded to zero bytes")
    return data


def detect_audio_suffix(data):
    """Best-effort file suffix for decoded reference audio, by magic bytes.

    Chatterbox loads the reference with librosa, which sniffs most
    formats itself; the suffix mainly keeps strict loaders happy.
    Defaults to .wav for anything unrecognized.
    """
    if data[:4] == b"RIFF":
        return ".wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"OggS":
        return ".ogg"
    return ".wav"


def duration_seconds(num_samples, sample_rate):
    """Duration of a waveform in seconds: samples / sample rate."""
    if sample_rate is None or int(sample_rate) <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if num_samples is None or int(num_samples) < 0:
        raise ValueError("num_samples must be a non-negative integer")
    return int(num_samples) / int(sample_rate)


def make_success(audio_base64, duration, processing_time, mode):
    """Assemble the success result in the exact contract shape."""
    return {
        "success": True,
        "audio_base64": audio_base64,
        "duration_seconds": round(float(duration), 3),
        "processing_time_seconds": round(float(processing_time), 3),
        "mode": mode,
    }


def make_error(message):
    """Assemble the failure result in the exact contract shape."""
    return {"success": False, "error": str(message)}


# ---------------------------------------------------------------------------
# Generation (torch / torchaudio / chatterbox are imported lazily here so
# the module stays importable - and testable - without them).
# ---------------------------------------------------------------------------


def _generate_wav_bytes(text, mode, ref_bytes):
    """Run the model once. Returns (wav_bytes, num_samples, sample_rate).

    Jobs run serially inside a RunPod queue worker, so mutating the
    model's current conditionals per job is safe here.
    """
    import torchaudio

    model = MODEL if MODEL is not None else load_model()
    ref_path = None
    try:
        if mode == "clone":
            # Chatterbox clones from a file path, not bytes - park the
            # decoded reference in a temp file for the duration of the job.
            # NOTE: the engine requires the reference to be LONGER than
            # 5 seconds (it asserts this); a shorter sample surfaces as a
            # plain job error, which is the honest outcome.
            fd, ref_path = tempfile.mkstemp(suffix=detect_audio_suffix(ref_bytes))
            with os.fdopen(fd, "wb") as fh:
                fh.write(ref_bytes)
            wav = model.generate(text, audio_prompt_path=ref_path)
        else:
            # Restore the built-in default voice: a previous clone job on
            # this worker may have replaced the model's conditionals with
            # the cloned voice (see load_model).
            if _BUILTIN_CONDS is not None:
                model.conds = _BUILTIN_CONDS
            wav = model.generate(text)
    finally:
        if ref_path and os.path.exists(ref_path):
            os.unlink(ref_path)

    wav = wav.detach().cpu().float()
    num_samples = int(wav.shape[-1])
    buffer = io.BytesIO()
    torchaudio.save(buffer, wav, _MODEL_SR, format="wav")
    return buffer.getvalue(), num_samples, _MODEL_SR


def handler(job):
    """RunPod queue-worker handler: job["input"] -> contract dict."""
    started = time.perf_counter()
    try:
        params = validate_input((job or {}).get("input"))
        ref_bytes = None
        if params["mode"] == "clone":
            ref_bytes = decode_base64_audio(params["ref_audio_base64"])
        audio_bytes, num_samples, sr = _generate_wav_bytes(
            params["text"], params["mode"], ref_bytes
        )
        return make_success(
            base64.b64encode(audio_bytes).decode("ascii"),
            duration_seconds(num_samples, sr),
            time.perf_counter() - started,
            params["mode"],
        )
    except InputError as exc:
        return make_error(str(exc))
    except Exception as exc:  # engine errors (e.g. ref shorter than 5s)
        return make_error(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Entrypoint. Module scope loads the model when BK_WORKER=1 (the Docker
# image sets it), so the weights are resident before the first job arrives;
# the __main__ block covers a manual `python handler.py` run as well.
# ---------------------------------------------------------------------------
if _LOAD_AT_IMPORT:
    load_model()

if __name__ == "__main__":
    if MODEL is None:
        load_model()
    import runpod

    runpod.serverless.start({"handler": handler})
