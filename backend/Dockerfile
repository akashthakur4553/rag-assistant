FROM python:3.11-slim

WORKDIR /app

# System deps for building llama-cpp-python and PyMuPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install Python deps. llama-cpp-python compiles from source, so this
# step takes a few minutes on the first build.
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download the embedding model and cross-encoder reranker during build
# so container startup is faster (no network hit at runtime).
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512) \
"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
