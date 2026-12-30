# SteeredMarigold (ICRA 2025) - inference on NYUv2 with the released Marigold weights
#
# Build:  docker build -t steeredmarigold:demo .
# Data:   docker/fetch_data.sh <data>       # NYUv2 labelled set (3.0 GB) and Marigold weights (4.5 GB)
# Run:    mkdir -p <out>
#         docker run --rm --gpus all --user "$(id -u):$(id -g)" \
#             -v <data>:/data:ro -v <out>:/out steeredmarigold:demo
# Quick:  add -e IMAGES=4 (numbers, no verdict). Other settings: see docker/run_demo.py.
#
# An NVIDIA GPU is needed: the steering step calls .to("cuda").
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1

# environment.yml: PyTorch 2.1.2 / CUDA 12.1 (the build on PyPI), torchvision 0.16.2, diffusers 0.25.0;
# xformers is never enabled by the code and is left out. requirements.txt gives no exact version for
# pillow, transformers and accelerate, and NumPy is not named: pinned to early 2024.
COPY requirements.txt /tmp/requirements.txt
RUN pip install torch==2.1.2 torchvision==0.16.2 diffusers==0.25.0 -r /tmp/requirements.txt \
        numpy==1.26.4 pillow==10.2.0 transformers==4.37.2 accelerate==0.26.1

WORKDIR /workspace
COPY . /workspace
ENV PYTHONPATH=/workspace:/workspace/docker MPLCONFIGDIR=/tmp/matplotlib HF_HOME=/tmp/huggingface

RUN useradd --create-home demo && mkdir -p /out && chown demo /out
USER demo

CMD ["python3", "docker/run_demo.py"]
