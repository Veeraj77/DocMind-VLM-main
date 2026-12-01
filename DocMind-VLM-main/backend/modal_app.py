"""
modal_app.py - Modal.com Serverless Deployment Configuration for DocMind v2.

This file deploys the DocMind FastAPI backend on serverless NVIDIA GPUs (L4 / A10G),
scaling down to 0 when idle to maximize the $30/month free credits.
"""
import os
from pathlib import Path
import modal

# -----------------------------------------------------------------------------
# 1. Persistent Cloud Volumes
# -----------------------------------------------------------------------------
# Caches Hugging Face model weights (~30 GB) so they persist across container boots
model_volume = modal.Volume.from_name("docmind-models", create_if_missing=True)

# Stores uploaded documents and the SQLite database (data/docmind.sqlite3)
data_volume = modal.Volume.from_name("docmind-data", create_if_missing=True)

# -----------------------------------------------------------------------------
# 2. Container Image Definition
# -----------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    # System dependencies for OpenCV, PyMuPDF, and ONNX Runtime
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libgomp1")
    # Core PyTorch + CUDA and ML libraries
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "transformers>=4.51.3,<5",
        "accelerate>=0.30",
        "bitsandbytes>=0.43",
        "safetensors>=0.4",
        "huggingface_hub>=0.23",
    )
    # DocMind backend and OCR dependencies
    .pip_install(
        "fastapi>=0.110",
        "uvicorn[standard]>=0.29",
        "python-multipart>=0.0.9",
        "pydantic>=2.6",
        "pydantic-settings>=2.2",
        "pymupdf>=1.24.3",
        "pillow>=10.0",
        "numpy>=1.26",
        "rapidocr-onnxruntime>=1.3.24",
    )
    # Mount the local DocMind backend Python package into the container
    .add_local_python_source("app")
)

# -----------------------------------------------------------------------------
# 3. Modal Application
# -----------------------------------------------------------------------------
app = modal.App("docmind-backend", image=image)

# -----------------------------------------------------------------------------
# 4. One-Time Setup Function: Download Models to Persistent Volume
# -----------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={"/root/.cache/huggingface": model_volume},
    timeout=1800,  # 30-minute allowance for initial download
)
def download_models():
    """
    Downloads Qwen2.5-VL-7B and Qwen2.5-7B into the persistent Modal Volume.
    Run this ONCE before deploying the web app:
        modal run modal_app.py::download_models
    """
    import os
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    print("==> [1/2] Downloading Qwen/Qwen2.5-VL-7B-Instruct to volume...")
    snapshot_download(
        repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        local_files_only=False,
    )
    print("==> [2/2] Downloading Qwen/Qwen2.5-7B-Instruct to volume...")
    snapshot_download(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        local_files_only=False,
    )
    model_volume.commit()
    print("==> Success! All model weights are committed to the 'docmind-models' volume.")


# -----------------------------------------------------------------------------
# 5. Production Serverless FastAPI ASGI Endpoint
# -----------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="L4",  # NVIDIA L4 (24 GB VRAM) @ $0.80/hr - plenty of headroom for both 7B models
    volumes={
        "/root/.cache/huggingface": model_volume,
        "/data": data_volume,
    },
    env={
        "DEMO_MODE": "false",
        "OFFLINE": "true",
        "DATA_DIR": "/data",
        "DB_PATH": "/data/docmind.sqlite3",
        "MIN_FREE_VRAM_GB": "12",
        "READ_ALL_PAGES": "true",
        "VLM_PAGE_CAP": "6",
        "HF_HOME": "/root/.cache/huggingface",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
    },
    scaledown_window=300,  # Keep container warm for 5 minutes of idle time
    timeout=600,          # 10 minutes max request duration
    startup_timeout=300,  # 5 minutes for initial 4-bit model load at boot
)
@modal.asgi_app()
def fastapi_app():
    """Mounts the DocMind FastAPI application on Modal."""
    from app.main import app as web_app
    return web_app

