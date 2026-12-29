FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ORT_THREADS=4

RUN pip install --no-cache-dir \
    numpy>=2.0.0 \
    pandas>=2.2.0 \
    scikit-learn>=1.5.0 \
    joblib>=1.4.0 \
    pyyaml>=6.0 \
    onnxruntime>=1.19.0 \
    transformers>=4.45.0 \
    fastapi>=0.115.0 \
    uvicorn[standard]>=0.32.0 \
    pydantic>=2.9.0

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

COPY configs ./configs
COPY artifacts ./artifacts

EXPOSE 8000

CMD ["uvicorn", "indicsupport.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
