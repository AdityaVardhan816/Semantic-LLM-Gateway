# Semantic LLM Gateway (v2)

A production-grade, OpenAI-compatible AI inference gateway built with **FastAPI**, **USearch HNSW**, **pgvector**, **Redis Lua**, **ONNX (`fastembed`)**, **scikit-learn**, **OpenTelemetry**, and **Prometheus/Grafana**. Engineered to cut LLM spend and tail latency while defending against semantic cache poisoning, thundering-herd misses, prompt injections, and multi-tenant budget overruns.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / App"] -->|"POST /v1/chat/completions (Sync or SSE)"| MW["Pure ASGI Middleware (X-Request-ID)"]
    MW --> Quota["Redis Lua Dual Limiter (RPM + TPM + Daily USD Reserve/Reconcile)"]
    Quota -->|"429 / 402"| Client
    Quota --> Sec["Security Guards (Prompt Injection + Luhn/Entropy Secret Scanner)"]
    Sec -->|"400 Blocked"| Client
    Sec --> Cache{"Two-Tier HNSW Cache"}
    Cache -->|"Tier 1: SHA-256 Exact (Redis)"| Hit["$0 Response + Quota Refund"]
    Cache -->|"Tier 2: ONNX bge-small + USearch HNSW / pgvector"| Poison{"Anti-Poison Verifier\n(Entities / Tech / Numbers / Negation)"}
    Poison -->|"Equivalent"| Hit
    Poison -->|"Slot Mismatch -> Reject"| Router["Calibrated ML Router (TF-IDF + Structural -> LR/MLP)"]
    Cache -->|"MISS / BYPASS"| Router
    Router -->|"Singleflight Coalescer (Sync & SSE)"| Leader["1 Leader Upstream Call (K-1 Followers Wait)"]
    Leader -->|"Retry + CB OPEN Failover"| Backup["Primary / Failover Providers"]
    Leader --> Shadow["Async Shadow Eval (Adaptive Policy)"]
    Leader --> OTel["OpenTelemetry Waterfall + SQLite/Postgres Ledger + /dashboard"]
    Hit --> OTel
```

---

## Advanced Engineering Upgrades (v2)

1. **Sub-Millisecond HNSW Vector Cache + Two-Stage Anti-Poisoning Guard:**
   * Replaced `O(N)` brute-force vector scans with **USearch HNSW** (`USearchVectorCacheStore`) locally and **`pgvector` HNSW** (`CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`) in Postgres, sustaining **`2.5 ms p50` / `3.7 ms p95` ANN search across 10,000 384-d vectors**.
   * **Anti-Poisoning Slot Verifier (`src/gateway/cache/anti_poison.py`):** Solves the classic semantic cache poisoning failure where *"Write binary search in Python"* matches *"Write binary search in Rust"* or *"Show examples with Redis"* matches *"without Redis"*. Verifies numeric literals, negation polarity, canonicalized tech nouns (`postgres == postgresql`), and capitalized entities before serving a semantic hit.
2. **Async "Singleflight" Request Coalescing (Sync & SSE):**
   * Coalesces concurrent identical cache misses onto a single in-flight upstream leader via `SingleflightGroup` (shared `asyncio.Future`) and `StreamingSingleflightGroup` (live chunk replay + fan-out queues), eliminating thundering-herd cost spikes.
3. **Calibrated ML Complexity Router + Shadow Evaluation (`training/train_router.py`):**
   * Trained a `CalibratedClassifierCV` (TF-IDF n-grams + 7 structural features) evaluated under **`StratifiedGroupKFold`** grouped by prompt category (zero template leakage across folds): **`ROC-AUC = 0.9612`**, **`F1 = 0.8590`**, **`Brier = 0.0822`**.
   * Supports `routing_policy="adaptive"`, dispatching non-blocking background shadow evaluations to the frontier tier and logging cosine agreement scores to the telemetry ledger.
4. **Two-Phase Redis Lua Quota Manager (RPM + TPM + Daily USD Budget):**
   * Atomically reserves estimated tokens and max USD pre-flight via Redis Lua (`_RESERVE_QUOTA_LUA`), then reconciles exact actual usage post-completion/streaming (`_RECONCILE_QUOTA_LUA`)—refunding 100% on cache hits and coalesced followers.
5. **Prompt Injection Defense & Shannon-Entropy Secret Scanner:**
   * Blocks instruction overrides, system-prompt exfiltration, jailbreaks, and delimiter hijacking (`PromptInjectionError`), while scanning credential assignments for high-entropy secrets (`H >= 4.2` bits/char) alongside Luhn-verified card & API key redaction.
6. **OpenTelemetry Span Waterfalls, Persistent Trace Ledger & 4-Page Minimalist Web UI:**
   * Records exact millisecond breakdowns per stage (`rate_and_quota`, `security_guards`, `ml_router`, `exact_cache_ms`, `embedding_ms`, `ann_search_ms`, `anti_poison_ms`, `upstream_or_singleflight`) in an async trace ledger (`src/gateway/telemetry/ledger.py`) powering a clean multi-page frontend:
     * **`/` (Overview):** Interactive zero-G physics landing page with scroll-pinned vector storytelling, live side-by-side latency race, and Fire-a-Packet SVG conduit.
     * **`/playground`:** Live SSE token streaming, real-time 5-step pipeline tracker, side-by-side `cost_aware` vs `quality_first` comparison, and 10× Singleflight burst launcher.
     * **`/telemetry` (also `/dashboard`):** Filterable trace ledger, OpenTelemetry waterfall bars, circuit-breaker chaos controls, and live tenant TPM/USD quota view.
     * **`/benchmarks`:** `StratifiedGroupKFold` scorecard, interactive SVG Pareto curve, threshold replay slider, and 10K USearch HNSW latency metrics.

---

## Verified Benchmarks, ML Metrics & Tests

| Evaluation / Benchmark | Measured Result |
| :--- | :--- |
| **Lint & Type Safety** | `ruff check`: **0 issues** · `mypy src` (39 files): **0 issues** |
| **Test Suite (`pytest`)** | **22 / 22 passed** (USearch HNSW, anti-poison entity/stack/number/negation swaps, 12× Singleflight coalescing, SSE coalescing, 402 budget / TPM limits, prompt injection, Shannon entropy, OTel traces, shadow evals, failover) |
| **ML Router Cross-Validation (`StratifiedGroupKFold`)** | **`ROC-AUC = 0.9612`**, **`F1@0.48 = 0.8590`** (`43.3%` pos rate across 600 prompts; Pareto sweep: `39.8%` to `31.7%` frontier escalation -> `56.6%` to `64.2%` cost savings) |
| **Offline Eval Gate (`evals/run_eval.py`)** | **100.0% ML Routing** (8/8), **100.0% Semantic Cache** (`0.8867–0.9695` ONNX cosine sim), **100.0% Anti-Poison Rejection** (4/4 adversarial pairs) |
| **10,000-Vector USearch HNSW ANN Search** | **`p50 = 2.499 ms`**, **`p95 = 3.709 ms`**, **`p99 = 4.267 ms`** |
| **300-Req Multi-Process Load + 15× Burst (`load_test.py`)** | **33.96 RPS** (24 concurrency), **300/300 HTTP 200**, **83.33% hit rate** (`150` exact, `100` semantic, `50` miss), **99.0% cost reduction** vs. frontier baseline, **`11` followers coalesced** in 15× burst |

---

## Quickstart

### 1. Run Locally & Open the Web UI

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"

# Optional: re-train & calibrate the ML complexity router
python -m training.train_router

# Terminal 1: Start Mock LLM upstream server
uvicorn mock_llm.server:app --port 8001

# Terminal 2: Start Gateway (with BAAI/bge-small ONNX semantic caching)
# PowerShell: $env:EMBEDDING_BACKEND="fastembed"; $env:SEMANTIC_SIMILARITY_THRESHOLD="0.85"
uvicorn gateway.main:app --port 8000
```

Open **`http://127.0.0.1:8000/`** for the interactive overview, **`/playground`** for live SSE streaming and policy comparisons, **`/telemetry`** for OpenTelemetry request waterfalls and 503 failover chaos testing, and **`/benchmarks`** for ML CV & Pareto replay.

### 2. Run Full Production Stack (Docker Compose)

```bash
docker compose up --build
```

Services: `gateway` (`:8000`), `mock-llm` (`:8001`), `postgres/pgvector` (`:5432`), `redis` (`:6379`), `prometheus` (`:9090`), `grafana` (`:3000`).

### 3. Run Verification Suite

```bash
ruff check src tests evals benchmarks training
mypy src
pytest -v
python evals/run_eval.py
python benchmarks/load_test.py
```
