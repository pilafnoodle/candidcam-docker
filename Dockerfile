# Use a standard Python image
FROM python:3.9-slim-bullseye

# 1. Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Install Python dependencies
# Use --extra-index-url so it can find opencv and mediapipe on PyPI
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    opencv-python \
    mediapipe \
    google-cloud-storage \
    numpy

# 3. Copy project files
COPY . .

# 4. Environment settings
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

CMD ["python", "pose_test.py"]
