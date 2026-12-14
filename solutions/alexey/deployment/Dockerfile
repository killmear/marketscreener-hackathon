FROM python:3.11.9-slim
WORKDIR /app
ENV PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY configs/ configs/
COPY manifests/ manifests/
COPY src/ src/
COPY artifacts/ artifacts/
RUN mkdir -p /app/data && chown 10001:10001 /app/data
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/ready',timeout=3)"
CMD ["python","-m","uvicorn","src.service.unified:create_app","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
