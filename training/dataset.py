from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptSample:
    text: str
    label: int  # 0 = fast tier sufficient, 1 = frontier reasoning required
    category: str


def build_training_dataset(seed: int = 42) -> list[PromptSample]:
    """Build a diverse 600-sample dataset including hard boundary/ambiguous prompts."""
    rng = random.Random(seed)
    samples: list[PromptSample] = []

    # --- FAST TIER (label = 0): factual lookup, short formatting, basic defs, simple syntax ---
    facts = [
        ("PostgreSQL default port", "What is the default port for PostgreSQL?"),
        ("Redis default port", "Which TCP port does Redis listen on by default?"),
        ("HTTP 429", "What does HTTP status code 429 mean?"),
        ("HTTP 503", "Define HTTP 503 Service Unavailable briefly."),
        ("REST idempotency", "Define idempotency in REST APIs in one sentence."),
        ("Docker container", "What is a Docker container?"),
        ("JSON format", "What does JSON stand for?"),
        ("Git merge", "Briefly summarize git merge."),
        ("Python list vs tuple", "What is the main difference between a Python list and tuple?"),
        ("SSL vs TLS", "What does TLS stand for in networking?"),
        ("ACID meaning", "What do the four letters in ACID stand for?"),
        ("DNS role", "What is the purpose of DNS?"),
        ("YAML basics", "Give a short example of a YAML key-value list."),
        ("Linux chmod", "What does chmod 755 do in Linux?"),
        ("SSH port", "What is the standard port number for SSH?"),
    ]
    prefixes_fast = ["", "Quick question: ", "Please answer concisely: ", "In 1-2 sentences, "]
    for _ in range(14):
        for cat, q in facts:
            p = rng.choice(prefixes_fast)
            txt = f"{p}{q[0].lower() + q[1:]}" if p.endswith(", ") else f"{p}{q}"
            samples.append(PromptSample(text=txt, label=0, category=f"fast_{cat}"))

    simple_tasks = [
        "Convert {n} Celsius to Fahrenheit.",
        "Convert {n} USD to cents.",
        "Format the date 2026-12-19 as ISO-8601.",
        "Write a one-line SQL query to select all columns from users.",
        "Write a Python list comprehension to square numbers 1 to {n}.",
        "Give me 3 bullet points on why caching speeds up APIs.",
        "Summarize the CAP theorem in two short sentences.",
        "Explain what an environment variable is.",
        "How do I check Python version from the command line?",
        "What command initializes a new git repository?",
    ]
    for i in range(60):
        tmpl = simple_tasks[i % len(simple_tasks)]
        samples.append(
            PromptSample(text=tmpl.format(n=rng.randint(10, 99)), label=0, category="fast_utility")
        )

    # --- HARD BOUNDARY CASES (both fast & frontier share similar vocabulary!) ---
    borderline_fast = [
        "Compare Redis eviction policies allkeys-lru vs volatile-lru briefly for a developer.",
        "Explain how PostgreSQL B-Tree indexes speed up SELECT queries in practice.",
        "Compare Python asyncio and threading at a high level for IO-bound FastAPI routes.",
        "Explain why distributed systems use exponential backoff with jitter on retries.",
        "Write a clean Python function to validate HMAC-SHA256 webhook signatures.",
        "Summarize the difference between Raft and Paxos in 3 concise bullet points.",
        "How do I debug a Docker container exiting with code 137?",
        "Explain the purpose of a dead-letter queue in webhook delivery systems.",
        "Write an SQL query using a window function to rank top {n} customers by spend.",
        "What trade-offs exist between REST and gRPC for internal microservices?",
    ]
    for i in range(70):
        txt = borderline_fast[i % len(borderline_fast)].format(n=rng.randint(3, 20))
        samples.append(PromptSample(text=txt, label=0, category="borderline_fast"))

    borderline_frontier = [
        "Compare B-Tree vs LSM-Tree write amplification, compaction stalls, and range scan latency under mixed workloads.",
        "Debug why an async FastAPI worker pool leaks memory and stalls the event loop when calling CPU-bound ONNX models.",
        "Analyze subtle edge cases in distributed token-bucket rate limiting across multi-node Redis clusters during clock skew.",
        "Design a zero-downtime database migration strategy for a 500M-row PostgreSQL outbox table with foreign keys.",
        "Evaluate consistency vs availability trade-offs in multi-region active-active webhook delivery with fencing tokens.",
        "Explain how to prevent semantic cache poisoning when numeric literals, negations, or entities shift slightly.",
    ]
    for i in range(70):
        txt = borderline_frontier[i % len(borderline_frontier)]
        samples.append(PromptSample(text=txt, label=1, category="borderline_frontier"))

    # --- FRONTIER TIER (label = 1): deep architecture, proofs, concurrency bugs, threat models ---
    frontier_templates = [
        (
            "distributed_arch",
            "Architect a multi-region {system} with {mechanism}, transactional outbox guarantees, "
            "and compare trade-offs between {proto_a} and {proto_b}. Must include failure modes, "
            "split-brain mitigation, and strict latency invariants.",
        ),
        (
            "concurrency_debug",
            "Debug this async Python service for deadlocks, race conditions, and memory leaks, "
            "then refactor using bounded semaphores and analyze time/space complexity:\n"
            "```python\nasync def dispatch(queue, lock):\n    async with lock:\n        "
            "item = await queue.get()\n        await process(item)\n```\nInclude edge cases step by step.",
        ),
        (
            "math_proof",
            "Prove rigorously why {algo} bounds {metric} to O({bound}) under adversarial load, "
            "derive the expected variance, and contrast mathematical invariants against {alt_algo}.",
        ),
        (
            "sql_perf",
            "Analyze why this PostgreSQL query degrades under 50M rows with concurrent writers, "
            "design a lock-free alternative using FOR UPDATE SKIP LOCKED and covering indexes, "
            "and evaluate write amplification trade-offs:\n"
            "```sql\nSELECT id, payload FROM {table} WHERE status = 'pending' ORDER BY created_at LIMIT 50;\n```",
        ),
        (
            "ml_derivation",
            "Derive the gradient update for {loss_fn} with L2 regularization, compare optimization "
            "trade-offs against {opt}, and diagnose causes of calibration drift (ECE) under covariate shift.",
        ),
        (
            "security_review",
            "Perform a formal threat model on {system} covering replay attacks, timing side-channels "
            "in HMAC verification, prompt injection privilege escalation, and strictly specify a JSON Schema "
            "mitigation checklist with zero trust invariants.",
        ),
    ]

    systems = ["payment ledger", "webhook delivery engine", "LLM inference router", "feature store"]
    mechanisms = ["idempotency keys", "consistent hashing", "vector clocks", "leases with fencing tokens"]
    protos = [("Raft consensus", "two-phase commit"), ("gRPC streaming", "Kafka partitioning")]
    algos = [
        ("consistent hashing with virtual nodes", "key movement", "K/N", "rendezvous hashing"),
        ("HyperLogLog", "cardinality estimation error", "1.04/sqrt(m)", "exact hash sets"),
        ("token bucket rate limiting", "burst overshoot", "B + r*t", "leaky bucket queues"),
    ]
    losses = [("binary cross-entropy", "AdamW"), ("focal loss", "L-BFGS"), ("InfoNCE contrastive loss", "SGD")]

    for i in range(190):
        cat, tmpl = frontier_templates[i % len(frontier_templates)]
        pa, pb = rng.choice(protos)
        algo, metric, bound, alt = rng.choice(algos)
        loss_fn, opt = rng.choice(losses)
        txt = tmpl.format(
            system=rng.choice(systems),
            mechanism=rng.choice(mechanisms),
            proto_a=pa,
            proto_b=pb,
            algo=algo,
            metric=metric,
            bound=bound,
            alt_algo=alt,
            table=rng.choice(["delivery_tasks", "ledger_entries", "outbox_events"]),
            loss_fn=loss_fn,
            opt=opt,
        )
        samples.append(PromptSample(text=txt, label=1, category=f"frontier_{cat}"))

    rng.shuffle(samples)
    return samples
