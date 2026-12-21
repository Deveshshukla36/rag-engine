FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag rag
# bake the ONNX MiniLM model (80 MB) into the image so containers start offline
ENV ONNX_DIR=/opt/onnx
RUN python -c "from rag.store import MiniLM; MiniLM().embed_query('warm up')"
COPY web web
COPY eval eval
COPY sample_docs sample_docs
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data OMP_NUM_THREADS=1
# hosts like Render or Spaces run as a non-root user: index dir must be writable
RUN mkdir -p /data && chmod -R a+rwX /data /opt/onnx
EXPOSE 7860
CMD ["sh", "-c", "uvicorn rag.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
