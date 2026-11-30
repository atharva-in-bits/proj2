"""Measure cache decisions on new financial questions and contention on the warm-hit path.

Run from the repository root with python -m scripts.evaluate_cache.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import fakeredis

from phase1_naive_rag import ROOT, percentile, run_metadata
from phase4_rerank_cache import RedisSemanticCache
from phase5_grounded_citations import GroundedRAGPipeline
from rag_core import EMBED_MODEL, load_embed_model


# Only the seed is cached. Positive and negative probes never populate the cache.
CASES = [
    ("What was Atlas revenue for fiscal 2024?",
     ["How much revenue did Atlas report for fiscal 2024?", "Give me Atlas sales for fiscal 2024."],
     ["What was Atlas revenue for fiscal 2023?", "What was Atlas domestic revenue for fiscal 2024?",
      "What was Atlas revenue from continuing operations for fiscal 2024?"]),
    ("What were Atlas diluted earnings per share for 2024?",
     ["How much did Atlas report in diluted earnings per share for 2024?",
      "Give me the 2024 diluted earnings per share for Atlas."],
     ["What were Atlas basic earnings per share for 2024?", "What were Atlas adjusted diluted earnings per share for 2024?",
      "What were Atlas diluted earnings per share for 2023?"]),
    ("What was Atlas operating cash flow in 2022?",
     ["How much operating cash flow did Atlas report in 2022?", "Tell me the operating cash flow for Atlas in 2022."],
     ["What was Atlas investing cash flow in 2022?", "What was Atlas quarterly operating cash flow in 2022?",
      "What was Atlas operating cash flow before working capital changes in 2022?"]),
    ("How much did Atlas spend on research and development in 2023?",
     ["What did Atlas spend on research and development in 2023?", "Give me Atlas spending on research and development in 2023."],
     ["How much did Atlas spend on research and development in 2024?",
      "How much did Atlas budget for research and development in 2023?",
      "How much did Atlas spend on research and development in Europe in 2023?"]),
]


# Written after the first probe set exposed qualifier collisions. Keep their results separate.
HOLDOUT = [
    ("What was Beacon international sales revenue in 2021?",
     ["How much international sales revenue did Beacon report in 2021?",
      "Tell me Beacon international sales revenue for 2021."],
     ["What was Beacon domestic sales revenue in 2021?", "What was Beacon sales revenue in 2021?",
      "What was Beacon international services revenue in 2021?"]),
    ("What was Beacon net income from discontinued operations in 2022?",
     ["Give me Beacon net income from discontinued operations for 2022.",
      "How much net income came from discontinued operations at Beacon in 2022?"],
     ["What was Beacon net income from continuing operations in 2022?",
      "What was Beacon net income from discontinued operations in 2021?",
      "What was Beacon after-tax net income from continuing operations in 2022?"]),
]


def benchmark():
    embedder = load_embed_model()
    cache = RedisSemanticCache(embedder=embedder, client=fakeredis.FakeRedis(decode_responses=True),
                               known_entities=["Atlas", "Beacon"])
    # Only cached payloads are used. Any unexpected miss fails the contention run.
    index = SimpleNamespace(embed_model=embedder, corpus=SimpleNamespace(version="probe-v1", nodes=[]))
    pipeline = GroundedRAGPipeline(index, verifier=None, cache=cache)
    scope = pipeline.scope(None)
    for seed, _, _ in CASES + HOLDOUT:
        payload = {"status": "verified", "answer": seed, "sources": [], "claims": [], "references": []}
        assert cache.store(seed, cache.embed_query(seed), scope, payload)

    rows = []
    for seed, safe, dangerous in CASES + HOLDOUT:
        split = "holdout" if (seed, safe, dangerous) in HOLDOUT else "original"
        for group, probes in (("safe", safe), ("dangerous", dangerous)):
            for query in probes:
                hit = cache.lookup(query, cache.embed_query(query), scope)
                rows.append({"split": split, "group": group, "seed": seed, "query": query,
                             "matched_seed": hit.matched_query if hit else None,
                             "similarity": hit.similarity if hit else None})
    safe = [r for r in rows if r["group"] == "safe"]
    dangerous = [r for r in rows if r["group"] == "dangerous"]
    contention = []
    seeds = [case[0] for case in CASES] * 6
    for limit in (1, 2):
        pipeline = GroundedRAGPipeline(index, verifier=None, cache=cache, max_concurrent_inference=limit)
        for workers in (1, 4):
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(pipeline.answer, seeds))
            elapsed = time.perf_counter() - start
            assert all(result.cache_hit for result in results)
            contention.append({"clients": workers, "inference_limit": limit, "requests": len(results),
                               "requests_per_second": len(results) / elapsed,
                               "latency_p95_ms": percentile([r.timings_ms["total"] for r in results], 95),
                               "embedding_queue_p95_ms": percentile([r.timings_ms["embedding_queue"] for r in results], 95)})
    return {"embedder": EMBED_MODEL, "threshold": cache.threshold, "backend": "isolated FakeRedis",
            "safe_probes": len(safe), "correct_safe_hits": sum(r["matched_seed"] == r["seed"] for r in safe),
            "wrong_safe_hits": sum(r["matched_seed"] not in (None, r["seed"]) for r in safe),
            "dangerous_probes": len(dangerous), "false_hits": sum(r["matched_seed"] is not None for r in dangerous),
            "rows": rows, "warm_hit_contention": contention, **run_metadata()}


if __name__ == "__main__":
    result = benchmark()
    path = ROOT / "results" / "benchmark" / "cache_probes.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{result['correct_safe_hits']}/{result['safe_probes']} safe hits; "
          f"{result['false_hits']}/{result['dangerous_probes']} dangerous false hits. Saved {path}")
