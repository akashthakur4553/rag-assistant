import sys
print(f"Python: {sys.executable}")
print(f"Version: {sys.version}\n")

checks = []

try:
    import fastapi
    checks.append(("fastapi", "OK", fastapi.__version__))
except ImportError as e:
    checks.append(("fastapi", "MISSING", str(e)))

try:
    import uvicorn
    checks.append(("uvicorn", "OK", uvicorn.__version__))
except ImportError as e:
    checks.append(("uvicorn", "MISSING", str(e)))

try:
    import sse_starlette
    checks.append(("sse-starlette", "OK", getattr(sse_starlette, "__version__", "installed")))
except ImportError as e:
    checks.append(("sse-starlette", "MISSING", str(e)))

try:
    import pydantic
    checks.append(("pydantic", "OK", pydantic.__version__))
except ImportError as e:
    checks.append(("pydantic", "MISSING", str(e)))

try:
    import sentence_transformers
    checks.append(("sentence-transformers", "OK", sentence_transformers.__version__))
except ImportError as e:
    checks.append(("sentence-transformers", "MISSING", str(e)))

try:
    import torch
    checks.append(("torch", "OK", torch.__version__))
except ImportError as e:
    checks.append(("torch", "MISSING", str(e)))

try:
    import faiss
    checks.append(("faiss-cpu", "OK", str(faiss.__version__) if hasattr(faiss, '__version__') else "installed"))
except ImportError as e:
    checks.append(("faiss-cpu", "MISSING", str(e)))

try:
    import fitz
    checks.append(("PyMuPDF", "OK", fitz.version[0] if hasattr(fitz, 'version') else "installed"))
except ImportError as e:
    checks.append(("PyMuPDF", "MISSING", str(e)))

try:
    import llama_cpp
    checks.append(("llama-cpp-python", "OK", getattr(llama_cpp, "__version__", "installed")))
except ImportError as e:
    checks.append(("llama-cpp-python", "MISSING", str(e)))

try:
    import huggingface_hub
    checks.append(("huggingface-hub", "OK", huggingface_hub.__version__))
except ImportError as e:
    checks.append(("huggingface-hub", "MISSING", str(e)))

try:
    import numpy
    checks.append(("numpy", "OK", numpy.__version__))
except ImportError as e:
    checks.append(("numpy", "MISSING", str(e)))

print("=" * 50)
print("DEPENDENCY CHECK")
print("=" * 50)
all_ok = True
for name, status, detail in checks:
    icon = "OK" if status == "OK" else "FAIL"
    print(f"  [{icon}]  {name:25s}  {detail}")
    if status != "OK":
        all_ok = False

print()
if all_ok:
    print("All dependencies installed. Testing embedding model...")
    print("(This downloads ~90 MB on first run)\n")

    from sentence_transformers import SentenceTransformer
    import time

    start = time.time()
    print("Loading all-MiniLM-L6-v2...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    elapsed = time.time() - start
    print(f"Loaded in {elapsed:.1f}s")

    vec = model.encode(["test sentence"])
    print(f"Embedding dimension: {vec.shape[1]}")
    print(f"\nEmbedding model works! Backend should start fine.")

    print("\n--- LLM model check ---")
    import os
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_name = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    found = False
    for root, dirs, files in os.walk(cache_dir):
        if model_name in files:
            fpath = os.path.join(root, model_name)
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            print(f"LLM model found: {fpath}")
            print(f"Size: {size_mb:.0f} MB")
            found = True
            break
    if not found:
        print(f"LLM model NOT downloaded yet.")
        print(f"It will download (~670 MB) on first question.")
        print(f"This is fine — the server will still start.")
else:
    print("Some dependencies are missing. Run:")
    print("  pip install -r requirements.txt")
