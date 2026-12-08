# Stage 1: build the ONNX model (heavy libraries stay in this stage)
FROM python:3.12-slim AS export
WORKDIR /build
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-export.txt .
RUN pip install --no-cache-dir -r requirements-export.txt
COPY src ./src
COPY scripts ./scripts
COPY outputs/lora/adapter ./outputs/lora/adapter
RUN python scripts/export_onnx.py --adapter outputs/lora/adapter --out /build/onnx_model

# Stage 2: small serving image
FROM python:3.12-slim
WORKDIR /srv
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src ./src
COPY --from=export /build/onnx_model ./onnx_model
ENV MODEL_DIR=/srv/onnx_model PORT=10000
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
