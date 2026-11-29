# AnomalyLens app image for NVIDIA DGX Spark (aarch64, Blackwell GPU).
# Base = NGC PyTorch (CUDA-enabled torch for aarch64). Bump the tag to a recent
# release from https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch
ARG BASE=nvcr.io/nvidia/pytorch:25.09-py3
FROM ${BASE}

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
