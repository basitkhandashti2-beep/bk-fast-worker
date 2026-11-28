# BK Fast Worker — Chatterbox TTS on RunPod Serverless

A RunPod Serverless **queue worker** (RunPod Python SDK `rp_handler` style — not an
HTTP server) that turns text into speech with **Chatterbox-Turbo** by Resemble AI
(MIT license, English), via the `chatterbox-tts` pip package.

## Why this worker exists

It replaces a public Qwen3-TTS worker whose fatal flaw was downloading **~7 GB of
model weights from Hugging Face on every fresh worker's first job** — two separate
1.7B checkpoints (preset + clone) — so most parallel jobs landed on cold workers
and took ~51 s each, and clone jobs could hang for minutes.

This worker removes that cost structurally:

- **Small model** — Chatterbox-Turbo is 350M parameters (~2 GB of weights).
- **Weights are baked into the Docker image at build time** (see the `BAKE` step
  in the Dockerfile). A fresh worker loads them from local disk; it never
  downloads weights at job time (`HF_HUB_OFFLINE=1` is set in the image).
- **Model loads once per worker process**, at startup — not per job.
- One model serves both preset and clone jobs (no second checkpoint).

## Contract

Jobs arrive as RunPod queue jobs; `handler(job)` reads `job["input"]` and returns
the result dict below.

### Input

| Field              | Type   | Required | Meaning |
|--------------------|--------|----------|---------|
| `text`             | string | **yes**  | What to speak. Callers split long scripts into ~300-character parts, one job per part; the worker does no chunking of its own. |
| `mode`             | string | no       | `"preset"` (default) or `"clone"`. Case-insensitive. |
| `ref_audio_base64` | string | clone only | Base64 of the voice sample (wav/mp3/flac/ogg). Must be **longer than 5 seconds** — the engine asserts this; the platform's stored samples are 10–20 s. |
| `ref_text`         | string | no       | Accepted and **ignored** — Chatterbox cloning needs no transcript. Kept so callers built for transcript-based engines keep working. |
| `language`         | string | no       | Accepted — the engine is **English only**; any value is treated as English. |
| `speaker`          | string | no       | Accepted and **ignored** — there are no named preset speakers. `"preset"` always uses Chatterbox's built-in default voice. |

### Output — success

```json
{
  "success": true,
  "audio_base64": "<base64-encoded WAV, 24 kHz>",
  "duration_seconds": 15.04,
  "processing_time_seconds": 3.812,
  "mode": "preset"
}
```

`duration_seconds` is computed from the generated waveform (samples / sample
rate). `processing_time_seconds` is measured inside the handler around the whole
job (validation + generation + encoding).

### Output — failure

```json
{ "success": false, "error": "human-readable reason" }
```

Invalid input (missing `text`, clone without a reference, bad base64, a
reference sample of 5 s or less, …) fails fast with a plain message and never
reaches the model.

### Behaviour notes (learned from the real package source)

- **Clone state is sticky in Chatterbox**: a clone call replaces the model's
  current voice conditionals. The handler captures the built-in default voice
  at load time and restores it before every preset job, so a preset job that
  runs after a clone job on the same worker still speaks in the default voice.
  (Jobs run serially per worker, so this is safe.)
- Every output carries Resemble AI's imperceptible **Perth watermark** — that
  is a property of the engine, not something this worker adds or can remove.
- Preset mode has exactly **one** voice (the model's built-in default). A
  library of distinct voices is served by giving each voice a fixed reference
  clip and calling it through clone mode — which is how the platform's
  clone-kind library profiles already work.

## Files

| File                    | Purpose |
|-------------------------|---------|
| `handler.py`            | The worker: contract validation, model singleton, generation. Model loading is guarded — importing the module never loads weights; loading happens under the runpod entrypoint (`BK_WORKER=1`, set in the image) or via an explicit `load_model()` call. |
| `Dockerfile`            | CUDA base, pinned deps, and the build-time weight bake. |
| `requirements.txt`      | `chatterbox-tts==0.1.7`, `runpod==2.4.0` (chatterbox pins its own torch/transformers stack). |
| `test_handler_local.py` | Offline smoke test for the pure helpers — no model, no GPU. |

## Local smoke test

```bash
python3 test_handler_local.py
# -> ALL 10 SMOKE TESTS PASSED
```

Covers: import-does-not-load-model, input validation (including the
accepted-and-ignored `speaker`/`language`/`ref_text` fields), base64
round-trip and rejection, audio-format sniffing, duration math, exact result
shapes, and that bad jobs are rejected before any generation.

## Deploy to RunPod

You need the image in a registry RunPod can pull (Docker Hub or GHCR), **or**
use RunPod's GitHub import, which builds it for you.

### Route A — build & push the image yourself

```bash
cd bk-fast-worker
docker build -t <your-registry>/bk-fast-worker:1.0.0 .
docker push <your-registry>/bk-fast-worker:1.0.0
```

The build downloads the Chatterbox-Turbo weights once and bakes them in; the
build **fails loudly** if the built-in voice file is missing. Expect a large
image (~9–10 GB: CUDA/PyTorch stack + ~2 GB weights).

Then in the RunPod console:

1. **Serverless → Templates → New Template**: container image =
   `<your-registry>/bk-fast-worker:1.0.0`, **container disk ≥ 25 GB**.
   No ports, no command override (the image's CMD runs the handler), no
   environment overrides needed (`HF_HOME`, `HF_HUB_OFFLINE`, `BK_WORKER`
   are already set in the image).
2. **Serverless → New Endpoint**: pick that template; GPU types **RTX 4090
   with RTX 3090 fallback** (24 GB class — e.g. `ADA_24,AMPERE_24`);
   workers min 0 / max 10, idle timeout 1 min, scaler QUEUE_DELAY — i.e.
   the same auto on/off settings as the current engine, so nothing bills
   while idle.
3. Note the new **endpoint id** and put it in the app's Admin → Engine
   settings (endpoint ids are swappable there; nothing else in the app
   changes — the job contract is the same shape the app already speaks,
   plus the `success` flag).

### Route B — RunPod GitHub import

1. Push this folder to a GitHub repo (the Dockerfile must be at the repo
   root, or point the import at this folder).
2. RunPod console → **Serverless → New Endpoint → Import from GitHub**:
   select the repo/branch. RunPod builds the image on its builders — the
   bake step runs there, so the resulting image already contains the
   weights.
3. Set the same GPU / worker / container-disk (≥ 25 GB) settings as Route A.

## Post-deploy benchmark (the number that matters)

Send **3 identical jobs back-to-back** (~300 characters, preset mode), e.g.:

```json
{"input": {"text": "The old lighthouse keeper climbed the spiral stairs every evening, carrying his lantern and a small notebook where he recorded the weather, the ships, and the colour of the sea. He had done this for forty years, and the town trusted his light more than the harbour clock.", "speaker": "ryan", "language": "English"}}
```

- Job 1 pays the ordinary worker cold start (container start + model load
  from local disk) — but **no download**.
- **Job 3's `processing_time_seconds` is the warm number. It must be under
  ~10 s** for ~15 s of audio. If it is not, do not swap the app's endpoint
  over — investigate first (wrong GPU class, weights not baked, image
  missing the bake layer).
- Repeat once in clone mode with a stored reference sample: warm clone
  jobs should land in the same few-seconds range.

## License

Chatterbox code and weights are MIT-licensed (Resemble AI); commercial use is
allowed. This worker's own code is part of the BK Voice Lab project.
