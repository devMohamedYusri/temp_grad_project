FROM python:3.11-slim

# Install system dependencies (required for OpenCV and uv)
RUN apt-get update && apt-get install -y \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency management
RUN pip install uv

# Set working directory
WORKDIR /app

# Copy dependency files first for caching
COPY pyproject.toml uv.lock ./

# Install dependencies
RUN uv sync --no-dev

# Copy the application code
COPY . .

# Download the models to populate the cache during build time
RUN uv run python scripts/download_models.py

# Create necessary directories
RUN mkdir -p data/outputs data/crops data/temp data/db

# Expose FastAPI port
EXPOSE 8000

# Run the production ASGI server
CMD ["uv", "run", "gunicorn", "src.api.main:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]
