# =============================================================================
# Aeterna Backend — Production Dockerfile
# Optimized for Google Cloud Run & Free-Tier Cloud Hosting
# =============================================================================

FROM python:3.11-slim

# Prevent Python from writing .pyc files to disk and ensure unbuffered stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Install minimal OS dependencies required for OpenCV and image decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies manifest
COPY requirements.txt ./

# -----------------------------------------------------------------------------
# CRUCIAL: Install CPU-only PyTorch & torchvision first
# Prevents pulling ~2.5GB+ CUDA/ROCm binaries from default PyPI index,
# slashing the final Docker image footprint down to ~400MB.
# -----------------------------------------------------------------------------
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source directories into container
COPY api/ ./api/
COPY training/ ./training/
COPY weights/ ./weights/
COPY shared/ ./shared/

# Expose container port (Cloud Run default)
EXPOSE 8080

# Launch FastAPI app with Uvicorn on 0.0.0.0:8080
CMD ["uvicorn", "api.meal_endpoint:app", "--host", "0.0.0.0", "--port", "8080"]
