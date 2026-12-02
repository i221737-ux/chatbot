FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PORT=8000

# CPU-only PyTorch (~200 MB instead of ~2.5 GB for the CUDA build); the trained model is tiny
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir flask==2.3.3 gunicorn==23.0.0

COPY . .

# One worker keeps all carts in one process; threads handle concurrent customers.
CMD gunicorn --workers 1 --threads 8 --timeout 60 --bind 0.0.0.0:${PORT} app:app
