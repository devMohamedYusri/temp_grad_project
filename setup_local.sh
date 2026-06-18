#!/bin/bash

# setup_local.sh - Qwen3-VL 4B Local Setup Script

echo "🔍 Checking for Ollama..."
if ! command -v ollama &> /dev/null
then
    echo "❌ Ollama not found. Please install it from https://ollama.com"
    exit 1
fi

echo "✅ Ollama found."

# Ensure persistence in Lightning AI
export OLLAMA_MODELS=/teamspace/studios/this_studio/.ollama/models
mkdir -p $OLLAMA_MODELS

echo "🚀 Pulling Qwen3-VL 4B model..."
echo "Note: This will be stored in $OLLAMA_MODELS to ensure persistence."
echo "Approx. 4.5GB - This may take a while."
ollama pull qwen3-vl:4b

echo ""
echo "🎉 Setup complete!"
echo "Make sure the Ollama service is running before starting the Assistant."
echo "You can start the service with: ollama serve"
