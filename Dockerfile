FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
COPY pyproject.toml README.md ./
COPY raumspur/ ./raumspur/
RUN python -m pip install --no-cache-dir . && mkdir -p /output && chown 10001:10001 /output
COPY weights/roomnet.safetensors weights/
USER 10001:10001
ENTRYPOINT ["python","-m","raumspur"]
CMD ["demo","--out","/output/trial"]
