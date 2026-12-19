from __future__ import annotations

import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

from gateway.cache.vector_store import CachedEntry, USearchVectorCacheStore


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _spawn_uvicorn(
    target: str, port: int, extra_env: dict[str, str], ready_path: str
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env.update(extra_env)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            target,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "error",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}{ready_path}"
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server {target} exited prematurely with {proc.returncode}")
        try:
            if httpx.get(url, timeout=0.5).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.1)
    proc.terminate()
    raise TimeoutError(f"Timed out waiting for {target} at {url}")


async def benchmark_usearch_10k_ann() -> dict[str, float]:
    """Micro-benchmark USearch HNSW ANN search latency across 10,000 normalized 384-d vectors."""
    rng = np.random.default_rng(42)
    store = USearchVectorCacheStore(embedding_dim=384, max_entries=12_000)
    now = time.time()
    vecs = rng.normal(size=(10_000, 384)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    t_ins = time.perf_counter()
    for i in range(10_000):
        await store.upsert(
            CachedEntry(
                cache_key=f"vec-{i}",
                prompt_text=f"Vector prompt {i}",
                embedding=vecs[i],
                response_content="ok",
                model="mock-fast-8b",
                provider="mock_primary",
                prompt_tokens=10,
                completion_tokens=10,
                created_at=now,
                expires_at=now + 3600,
            )
        )
    insert_sec = time.perf_counter() - t_ins

    queries = rng.normal(size=(200, 384)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    lat_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        await store.search(q, threshold=0.95)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_sorted = sorted(lat_ms)
    return {
        "index_size": 10_000,
        "ingest_10k_sec": round(insert_sec, 3),
        "ann_search_p50_ms": round(_percentile(lat_sorted, 50), 3),
        "ann_search_p95_ms": round(_percentile(lat_sorted, 95), 3),
        "ann_search_p99_ms": round(_percentile(lat_sorted, 99), 3),
    }


async def run_benchmark(total_requests: int = 300, concurrency: int = 24) -> dict[str, object]:
    ann_stats = await benchmark_usearch_10k_ann()

    mock_port = _free_port()
    gw_port = _free_port()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tel_db = Path(tmpdir) / "bench_telemetry.db"
        mock_proc = _spawn_uvicorn(
            "mock_llm.server:app",
            mock_port,
            {
                "MOCK_FAST_TTFT_MS": "30",
                "MOCK_FRONTIER_TTFT_MS": "110",
                "MOCK_TOKEN_DELAY_MS": "2",
            },
            "/health",
        )
        gw_proc = _spawn_uvicorn(
            "gateway.main:app",
            gw_port,
            {
                "GATEWAY_ENV": "local",
                "MOCK_LLM_BASE_URL": f"http://127.0.0.1:{mock_port}",
                "TELEMETRY_DB_URL": f"sqlite+aiosqlite:///{tel_db.as_posix()}",
                "VECTOR_STORE_BACKEND": "usearch",
                "EMBEDDING_BACKEND": "fastembed",
                "SEMANTIC_SIMILARITY_THRESHOLD": "0.85",
                "ROUTER_MODE": "hybrid_ml",
                "RATE_LIMIT_CAPACITY": "5000",
                "RATE_LIMIT_REFILL_PER_SEC": "2000.0",
                "TPM_LIMIT_PER_MIN": "5000000",
                "DAILY_USD_BUDGET": "500.0",
                "LOG_LEVEL": "ERROR",
            },
            "/health/ready",
        )
        gw_url = f"http://127.0.0.1:{gw_port}"

        workload_prompts = [
            "Explain Redis eviction policies in production",
            "How do Redis eviction policies work in production?",
            "What is the default port for PostgreSQL?",
            "Tell me PostgreSQL default port number",
            "Define idempotency in REST APIs",
            "Architect a distributed webhook engine using PostgreSQL SKIP LOCKED and compare trade-offs.\n```python\nasync def dispatch(): pass\n```",
        ]
        miss_topics = [
            "Kubernetes CrashLoopBackOff memory limit troubleshooting",
            "PostgreSQL autovacuum bloat mitigation strategies",
            "PyTorch DataLoader pin_memory and num_workers tuning",
            "Nginx TLS 1.3 OCSP stapling configuration guide",
            "Kafka consumer group rebalance storm prevention",
            "AWS ECS Fargate graceful SIGTERM draining steps",
            "Consistent hashing virtual nodes distribution math",
            "gRPC HTTP/2 multiplexing head-of-line blocking",
            "Linux epoll edge-triggered vs level-triggered behavior",
            "B-Tree page split write amplification in InnoDB",
        ]

        sem = asyncio.Semaphore(concurrency)
        latencies_ms: list[float] = []
        status_counts: dict[int, int] = {}
        cache_counts: dict[str, int] = {}
        coalesced_count = 0
        actual_cost = 0.0
        baseline_cost = 0.0

        try:
            async with httpx.AsyncClient(base_url=gw_url, timeout=20.0) as client:
                for seed in (
                    workload_prompts[0],
                    workload_prompts[2],
                    workload_prompts[4],
                    workload_prompts[5],
                ):
                    await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "auto",
                            "messages": [{"role": "user", "content": seed}],
                            "temperature": 0.1,
                        },
                        headers={"X-Tenant-ID": "warmup"},
                    )

                # Test 15x thundering-herd burst on a fresh uncached prompt -> Singleflight proof
                burst_resps = await asyncio.gather(
                    *(
                        client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "auto",
                                "messages": [
                                    {"role": "user", "content": "Explain Raft leader election term numbers"}
                                ],
                                "temperature": 0.1,
                            },
                            headers={"X-Tenant-ID": f"burst-{j}"},
                        )
                        for j in range(15)
                    )
                )
                burst_coalesced = sum(
                    1 for r in burst_resps if r.headers.get("X-Gateway-Coalesced") == "true"
                )

                async def shoot(i: int) -> None:
                    nonlocal actual_cost, baseline_cost, coalesced_count
                    if i % 6 == 0:
                        topic = miss_topics[(i // 6) % len(miss_topics)]
                        prompt = f"{topic} (case {i})"
                    else:
                        prompt = workload_prompts[i % len(workload_prompts)]
                    payload = {
                        "model": "auto",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                    }
                    async with sem:
                        t0 = time.perf_counter()
                        resp = await client.post(
                            "/v1/chat/completions",
                            json=payload,
                            headers={"X-Tenant-ID": f"bench-tenant-{i % 10}"},
                        )
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        latencies_ms.append(elapsed)
                        status_counts[resp.status_code] = status_counts.get(resp.status_code, 0) + 1
                        if resp.status_code == 200:
                            gw_meta = resp.json()["gateway"]
                            c_stat = gw_meta["cache_status"]
                            cache_counts[c_stat] = cache_counts.get(c_stat, 0) + 1
                            if gw_meta["singleflight_coalesced"]:
                                coalesced_count += 1
                            actual_cost += gw_meta["actual_cost_usd"]
                            baseline_cost += gw_meta["baseline_cost_usd"]

                t_start = time.perf_counter()
                await asyncio.gather(*(shoot(i) for i in range(total_requests)))
                total_wall = time.perf_counter() - t_start
        finally:
            gw_proc.terminate()
            mock_proc.terminate()
            gw_proc.wait(timeout=5)
            mock_proc.wait(timeout=5)

    lat_sorted = sorted(latencies_ms)
    hits = (
        cache_counts.get("EXACT_HIT", 0)
        + cache_counts.get("SEMANTIC_HIT", 0)
        + cache_counts.get("COALESCED", 0)
    )
    savings_pct = ((baseline_cost - actual_cost) / baseline_cost * 100.0) if baseline_cost else 0.0

    return {
        "usearch_10k_ann_benchmark": ann_stats,
        "singleflight_15x_burst_coalesced": burst_coalesced,
        "total_requests": total_requests,
        "concurrency": concurrency,
        "wall_time_sec": round(total_wall, 3),
        "throughput_rps": round(total_requests / total_wall, 2),
        "status_counts": status_counts,
        "cache_breakdown": cache_counts,
        "cache_and_coalesce_hit_rate_pct": round((hits / total_requests) * 100.0, 2),
        "overall_latency_ms": {
            "p50": round(_percentile(lat_sorted, 50), 2),
            "p95": round(_percentile(lat_sorted, 95), 2),
            "p99": round(_percentile(lat_sorted, 99), 2),
            "mean": round(statistics.mean(lat_sorted), 2),
        },
        "baseline_frontier_cost_usd": round(baseline_cost, 6),
        "actual_cost_usd": round(actual_cost, 6),
        "cost_savings_pct": round(savings_pct, 2),
    }


if __name__ == "__main__":
    res = asyncio.run(run_benchmark())
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
