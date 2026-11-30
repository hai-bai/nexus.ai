FROM python:3.12-slim

WORKDIR /app/offline_chatbot

# Copy application code
COPY app.py backends.py engine.py storage.py sandbox.py \
     benchmark.py cli.py turso_sync.py knowledge.py __init__.py ./
COPY static/ static/

# No pip dependencies — stdlib only
# Cloud Run sets PORT env var
ENV PORT=8080
ENV PYTHONUNBUFFERED=1

# Cloud Run environment detection
ENV CLOUD_RUN=1

RUN mkdir -p /var/lib/nexus && chown 65534:65534 /var/lib/nexus && chmod 700 /var/lib/nexus
USER 65534:65534
EXPOSE 8080

CMD ["python3", "app.py", "--host", "0.0.0.0", "--port", "8080", "--allow-remote", "--db", "/var/lib/nexus/owner.db"]
