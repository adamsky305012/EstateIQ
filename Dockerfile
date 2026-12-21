# Build stage: acquire data, compare algorithms, and serialize the model.
# This is build-time work; it is not part of the runtime API process.
FROM python:3.11-slim AS trainer
WORKDIR /build
COPY requirements-training.txt .
RUN pip install --no-cache-dir -r requirements-training.txt
COPY ml ./ml
COPY data ./data
COPY artifacts ./artifacts
RUN python -m ml.train

# Runtime stage: only the API, frontend, dependencies, and prebuilt artifact.
FROM python:3.11-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY app ./app
COPY --from=trainer /build/artifacts ./artifacts
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
