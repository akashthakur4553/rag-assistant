import sys
print(f"Python: {sys.executable}\n")

print("Step 1: importing numpy...")
import numpy as np
print(f"  numpy {np.__version__} OK")

print("Step 2: importing faiss...")
import faiss
print(f"  faiss OK")

print("Step 3: loading embedding model...")
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
print(f"  model loaded OK")

print("Step 4: encoding text...")
texts = ["Hello world", "This is a test"]
embeddings = model.encode(texts)
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings.astype(np.float32)
print(f"  encoded OK, shape: {embeddings.shape}")

print("Step 5: building FAISS index...")
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
print(f"  index created OK")

print("Step 6: adding vectors to index...")
index.add(embeddings)
print(f"  added OK, total: {index.ntotal}")

print("Step 7: searching...")
scores, indices = index.search(embeddings[:1], 2)
print(f"  search OK, scores: {scores}")

print("Step 8: importing llama_cpp...")
try:
    import llama_cpp
    print(f"  llama_cpp OK")
except Exception as e:
    print(f"  llama_cpp FAILED: {e}")

print("\n=== ALL STEPS PASSED ===")
print("If you see this, the crash is somewhere else.")
