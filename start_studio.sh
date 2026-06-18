#!/bin/bash

echo "🚀 Starting Lightning AI Studio Environment for Multi-Search API..."

# Ensure Ollama is installed (Lightning AI resets system directories after sleep)
if ! command -v ollama &> /dev/null
then
    echo "⬇️ Ollama not found. Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

echo "🤖 Starting Ollama daemon..."
export OLLAMA_MODELS=/teamspace/studios/this_studio/.ollama/models

# ── VRAM budget: reserve headroom for GPU models loaded by the API server ──
# qwen3-vl:4b uses ~4.5 GB of VRAM. Setting a cap prevents Ollama from
# trying to fit the full model in one shot and competing with SDXL pipelines.
# -1 means "use as much as available" — do NOT use that here.
export OLLAMA_GPU_OVERHEAD=2147483648   # 2 GB safety margin (bytes)

ollama serve > /tmp/ollama.log 2>&1 &
OLLAMA_PID=$!

# Wait for Ollama to be ready
echo "⏳ Waiting for Ollama to start..."
sleep 5

echo "⬇️ Pulling the qwen3-vl:4b model (if not already downloaded)..."
ollama pull qwen3-vl:4b



# Start the FastAPI server using Uvicorn
echo "🌐 Starting FastAPI Server..."
# IMPORTANT: Use a SINGLE worker process (-w 1).
# The GPU models (SDXL, ControlNet, IP-Adapter, YOLO) are loaded once per
# process via the ModelManager singleton. Running multiple workers would fork
# the process and cause each worker to independently load all models into VRAM,
# multiplying VRAM usage by the worker count and causing OOM on any GPU.
# Concurrency is handled internally by FastAPI's async event loop + background
# task threads — a single Uvicorn worker is sufficient.
uv run gunicorn src.api.main:app \
    -w 1 \
    -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000 \
    --timeout 600 \
    --graceful-timeout 30 \
    --keep-alive 5

# When uvicorn is killed, also kill ollama
kill $OLLAMA_PID
