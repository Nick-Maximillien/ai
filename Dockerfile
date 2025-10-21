# Use a slim Python base image
FROM python:3.10-slim

# Prevent .pyc files and buffer output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONIOENCODING=utf-8
ENV ENVIRONMENT=production

# Set working directory
WORKDIR /app

# ⚡ System dependencies (no dev tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    curl \
    redis-tools \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ✅ Install pip and Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ✅ Install torch + torchvision (CPU build — standard PyPI version works on Render)
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    torchvision==0.16.0

# ✅ Cleanup unused files
RUN rm -rf /root/.cache /usr/local/share/doc /usr/local/share/man

# ✅ Copy application code last (preserve Docker cache)
COPY app/ ./app/
COPY *.py .

# 🌐 Expose FastAPI port (Render default)
EXPOSE 8000

# ✅ Start FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "120"]
