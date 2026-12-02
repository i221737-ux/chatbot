FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PORT=8000

# No PyTorch: the trained model is served with NumPy (models/intent_model.npz)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user . .

EXPOSE 8000
# One worker keeps all carts in one process; threads handle concurrent customers.
CMD gunicorn --workers 1 --threads 8 --timeout 60 --bind 0.0.0.0:${PORT} app:app
