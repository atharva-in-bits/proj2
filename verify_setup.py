"""
Verification & Smoke Test Script for LARP RAG Pipeline Environment.
Checks virtual environment isolation, .env loading, package imports, and Qdrant in-memory client.
"""
import os
import sys

def mask_value(val: str) -> str:
    if not val:
        return "<empty>"
    if len(val) <= 6:
        return "*" * len(val)
    return val[:2] + "*" * (len(val) - 4) + val[-2:]

def main():
    print("=" * 60)
    print("LARP MULTI-STAGE RAG PIPELINE - ENVIRONMENT VERIFICATION")
    print("=" * 60)

    # 1. Virtual Environment Check
    in_venv = (sys.prefix != sys.base_prefix) or ("venv" in sys.prefix.lower()) or ("venv" in sys.executable.lower())
    print(f"\n[1] Python Executable: {sys.executable}")
    print(f"    Python Version:    {sys.version.split()[0]}")
    if in_venv:
        print("    [✓] Virtual Environment: ACTIVE (.venv)")
    else:
        print("    [X] Virtual Environment: NOT IN VENV!")
        sys.exit(1)

    # 2. .env Configuration Check
    from dotenv import load_dotenv
    load_dotenv()

    # Qdrant and Redis have working defaults (in-memory / auto); only the app mode is required.
    required_env_vars = ["APP_ENV"]
    print("\n[2] Environment Variables (.env):")
    missing_vars = []
    for var in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "QDRANT_URL", "QDRANT_PATH", "REDIS_URL", "CACHE_BACKEND"):
        if os.getenv(var):
            print(f"    [✓] {var}: {mask_value(os.getenv(var)) if 'KEY' in var else os.getenv(var)}")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        print("    [!] No LLM key set: the API will run in retrieval-only mode.")
    for var in required_env_vars:
        val = os.getenv(var)
        if val is not None:
            masked = mask_value(val) if "KEY" in var or "SECRET" in var or "TOKEN" in var else val
            print(f"    [✓] {var}: {masked}")
        else:
            print(f"    [X] {var}: MISSING")
            missing_vars.append(var)

    if missing_vars:
        print(f"    [ERROR] Missing required environment variables: {missing_vars}")
        sys.exit(1)

    # 3. Import Check & Version Reporting
    print("\n[3] Core Dependencies Import Check:")
    packages = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("pydantic", "pydantic"),
        ("python-dotenv", "dotenv"),
        ("qdrant-client", "qdrant_client"),
        ("pymupdf (fitz)", "fitz"),
        ("rank-bm25", "rank_bm25"),
        ("llama-index-core", "llama_index.core"),
        ("llama-index-vector-stores-qdrant", "llama_index.vector_stores.qdrant"),
        ("llama-index-embeddings-huggingface", "llama_index.embeddings.huggingface"),
        ("redis", "redis"),
        ("sentence-transformers", "sentence_transformers"),
        ("ragas", "ragas"),
        ("pytest", "pytest"),
        ("httpx", "httpx"),
    ]

    import importlib
    failed_imports = []
    for pkg_name, module_name in packages:
        try:
            mod = importlib.import_module(module_name)
            ver = getattr(mod, "__version__", "unknown")
            print(f"    [✓] {pkg_name} (v{ver})")
        except Exception as e:
            print(f"    [X] {pkg_name} failed to import: {e}")
            failed_imports.append((pkg_name, str(e)))

    if failed_imports:
        print(f"    [ERROR] {len(failed_imports)} packages failed to import.")
        sys.exit(1)

    # 4. In-Memory Qdrant Initialization Smoke Test
    print("\n[4] In-Memory Qdrant Smoke Test:")
    try:
        import qdrant_client
        qdrant_loc = os.getenv("QDRANT_LOCATION", ":memory:")
        client = qdrant_client.QdrantClient(location=qdrant_loc)
        collections = client.get_collections()
        print(f"    [✓] QdrantClient successfully initialized (location='{qdrant_loc}')")
        print(f"    [✓] Collections retrieved: {len(collections.collections)} collections")
    except Exception as e:
        print(f"    [X] QdrantClient initialization failed: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("ALL CHECKS PASSED SUCCESSFULLY! ENVIRONMENT IS READY.")
    print("=" * 60)
    sys.exit(0)

if __name__ == "__main__":
    main()
