# BK Fast Worker - Chatterbox TTS on RunPod Serverless.
#
# The decisive difference from the slow worker this replaces: the model
# weights are downloaded and BAKED INTO THE IMAGE at build time (see the
# "BAKE" step below). A fresh worker loads them from its local disk -
# it never downloads weights at job time.
#
# Base image: the same runpod/base CUDA 12.1 image the known-good
# community Chatterbox worker uses. Target GPUs: RTX 4090 / RTX 3090
# (24 GB) on RunPod hosts with current NVIDIA drivers.

FROM runpod/base:0.6.3-cuda12.1.0

# Python 3.11 is Chatterbox's tested interpreter (chatterbox-tts requires
# >= 3.10); make it the default python, like the community worker does.
RUN ln -sf $(which python3.11) /usr/local/bin/python && \
    ln -sf $(which python3.11) /usr/local/bin/python3

# git: chatterbox-tts pulls resemble-perth from a git URL during install.
# libsndfile1 + ffmpeg: robust decoding of wav/mp3 clone references
# (librosa / soundfile) inside the engine.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

COPY handler.py .

# ---------------------------------------------------------------------------
# BAKE THE WEIGHTS INTO THE IMAGE.
# HF_HOME is set first so the Hugging Face cache lands in a known layer.
# load_model(device="cpu") performs the same snapshot_download the worker
# would otherwise do on its first job - once, here, at build time
# (~2 GB for Chatterbox-Turbo instead of ~7 GB x 2 checkpoints for the
# old Qwen worker). The assert makes the build FAIL LOUDLY if the
# built-in default voice (conds.pt) is missing, instead of shipping an
# image whose preset mode breaks at runtime.
# ---------------------------------------------------------------------------
ENV HF_HOME=/opt/hf-cache
RUN python -c "import handler; m = handler.load_model(device='cpu'); \
assert getattr(m, 'conds', None) is not None, 'built-in voice conds.pt missing'; \
print('BK Fast Worker: weights baked OK, sample rate =', m.sr)"

# From here on the worker must never reach for the network to get weights:
# the HF cache inside the image is complete. BK_WORKER=1 tells handler.py
# to load the model at process start (module scope), before the first job.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    BK_WORKER=1 \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "/app/handler.py"]
