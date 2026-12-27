FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt
COPY app.py model.py ./
COPY artifacts/mnist-12.onnx ./artifacts/mnist-12.onnx
# The service needs directory traversal as well as read access to the weights.
RUN chmod 0555 /app/artifacts && chmod 0444 /app/artifacts/mnist-12.onnx
USER 10001:10001
RUN python -c "from model import MNIST; MNIST()"
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
