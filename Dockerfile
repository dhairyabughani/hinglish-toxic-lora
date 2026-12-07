FROM python:3.11-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY src ./src
# Train first, then copy the adapter: outputs/lora/adapter
COPY outputs/lora/adapter ./outputs/lora/adapter

ENV ADAPTER_DIR=/srv/outputs/lora/adapter
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
