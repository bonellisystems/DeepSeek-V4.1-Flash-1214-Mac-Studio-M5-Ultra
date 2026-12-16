#!/opt/homebrew/bin/python3
"""Project Hyperion M5 — Real High-Entropy 128-Token Paired KLD & Top-1/Top-5 Parity Gate.

Eliminates Wave 1-A's synthetic 6-doc KLD degeneracy (where repetitive templates caused
p(top1) ≈ 1.0 and H ≈ 0.000 nats, concentrating 100% of KL onto 2 tokens).

Suite construction:
  - 16 diverse, realistic, strictly deterministic long-context documents:
      * 8 documents at ~4K context (4,096 tokens) -> 64 continuation positions
      * 8 documents at ~16K context (16,384 tokens) -> 64 continuation positions
    Covering 5 distinct domains:
      1. Systems & Architecture Technical Prose (GPU/Metal/NAX, consensus, NVMe/io_uring, compilers)
      2. Systems Code (C++23 lock-free structures, Rust async/arena, Python ML/compiler kernels)
      3. Graduate Math / Physics / CS Theory Proofs (spectral graph theory, stat mech, convex opt, info theory)
      4. Multi-Turn JSON & Tool-Use Agent Dialogues (incident triage, DB/K8s/git diagnostics)
      5. Dense Analytical Summaries (semiconductor yields, clinical biostatistics, grid thermodynamics)
  - 8 distinct, hand-authored, non-repetitive open-ended continuation tails per document
    (= 128 high-entropy next-token distributions total). Every cut point lands on a natural
    semantic branching point (never mid-boilerplate or mid-UUID), yielding genuine multi-token
    entropy (typically H > 1.0–2.5 nats).
  - Captures `logprobs=256`, `temperature=0.0`, `max_tokens=1` via `/v1/completions` using exact
    tokenized `prompt` token IDs (`enable_mtp=False, enable_pld=False, enable_drafter=False`).

Usage:
  # Capture reference (e.g. Arm 0 lossless)
  python3 bench/kld_natural_128.py --capture --url http://127.0.0.1:8080 --arm arm0_lossless --out results/kld128_arm0.json

  # Capture candidate (e.g. Arm 2 TurboNAX)
  python3 bench/kld_natural_128.py --capture --url http://127.0.0.1:8080 --arm arm2_turbonax --out results/kld128_arm2.json

  # Compare & enforce PASS/FAIL parity gate (exits non-zero on regression)
  python3 bench/kld_natural_128.py --compare results/kld128_arm0.json results/kld128_arm2.json --max-mean-kl 0.002

  # Offline suite inspection (no server needed)
  python3 bench/kld_natural_128.py --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SUITE_VERSION = "hyperion-kld-natural-128-v1"
DEFAULT_SEED = 20261214


# ---------------------------------------------------------------------------
# Rich, realistic, non-repetitive domain corpora + 16 x 8 = 128 hand-authored
# high-entropy continuation cut points
# ---------------------------------------------------------------------------

DOC_SPECS: list[dict[str, Any]] = [
    # --- 8 x 4K Context Documents (docs 0..7 -> 64 positions) ---
    {
        "doc_id": 0,
        "slug": "prose_metal_nax_4k",
        "domain": "technical_prose",
        "target_ctx": 4096,
        "title": "Unified-Memory Metal 4.1 NAX Matrix-Tile Scheduling and Memory Bandwidth Bottlenecks",
        "topic_family": "gpu_arch",
        "tails": [
            "After profiling forty-layer Mixture-of-Experts prefills across both 4K and 64K sequence lengths, the engineering team concluded that the single most underappreciated source of GPU stall cycles is",
            "When transitioning a quantized GEMM pipeline from FP16 register accumulators to native INT8 tensor tiles with per-channel rescaling, the subtle numerical failure mode that first surfaces in deep layers is",
            "Although unified memory eliminates PCIe copy overhead between host and device, large resident checkpoints still contend with the operating system's wired page budget whenever",
            "In evaluating whether to fuse RMSNorm directly into the downstream projection epilogue rather than materializing an intermediate buffer, the break-even threshold depends primarily on",
            "During long-context prefill chunks exceeding thirty thousand tokens, threadgroup occupancy drops unexpectedly unless the kernel scheduler explicitly balances",
            "One surprising finding from hardware performance counters was that reducing command-buffer submission frequency improved wall-clock throughput even though individual kernel latency",
            "To prevent register spills from silently degrading arithmetic intensity on wide attention heads, compiler authors increasingly rely on",
            "If the serving team wants to push concurrent decode slots from eight to sixty-four without breaching tail latency budgets, the highest-leverage architectural change will be",
        ],
    },
    {
        "doc_id": 1,
        "slug": "prose_raft_storage_4k",
        "domain": "technical_prose",
        "target_ctx": 4096,
        "title": "Fault-Tolerant Consensus Logs, NVMe Write-Barrier Ordering, and Tail-Latency Amplification",
        "topic_family": "distributed_systems",
        "tails": [
            "Under asymmetric network partitions where leader heartbeats succeed in one direction while append-entries RPCs experience packet reordering, naive Raft implementations often suffer from",
            "Replacing legacy POSIX asynchronous I/O with submission-queue polling over NVMe namespaces significantly lowers median write latency, yet operators must still guard against",
            "During rolling cluster upgrades across heterogeneous storage nodes, subtle checksum mismatches between in-memory write-ahead logs and compacted SSTables usually trace back to",
            "When designing admission control for multi-tenant consensus groups sharing a single physical flash array, static rate limits perform poorly because",
            "A common misconception in distributed storage benchmarking is that linearizable reads require routing every query through the Raft log; in practice, lease-based protocols fail only when",
            "To keep snapshot transfers from starving foreground replication traffic during node recovery, production clusters generally separate",
            "Analyzing ninety-ninth-percentile commit latency across three availability zones showed that the dominant contributor during peak traffic was not disk fsync time, but rather",
            "Before enabling speculative pipelining for follower log appends, a careful systems architect should verify that the state machine properly handles",
        ],
    },
    {
        "doc_id": 2,
        "slug": "code_cpp23_ringbuf_4k",
        "domain": "systems_code",
        "target_ctx": 4096,
        "title": "C++23 Wait-Free SPSC/MPMC Ring Buffer, Cache-Line Padding, and Epoch Reclamation",
        "topic_family": "cpp_systems",
        "tails": [
            "```cpp\n// Note: In high-contention MPMC dequeue paths, relaxing the memory order\n// from memory_order_acq_rel to memory_order_acquire is only safe when\n// ",
            "```cpp\n// When a producer stalls mid-reservation inside a bounded ring buffer,\n// downstream consumers observing the sequence counter must decide whether to\n// ",
            "```cpp\n// Benchmark regression investigation: moving the head and tail atomics\n// onto separate 128-byte cache lines eliminated false sharing, however\n// ",
            "```cpp\n// Design review comment on EpochGuard::retire():\n// If a thread parks inside a blocking syscall while holding a pinned epoch,\n// the reclamation queue will\n// ",
            "```cpp\n// Edge-case analysis for zero-copy scatter-gather ring descriptors:\n// Before wrapping the DMA cursor back to index zero, the driver must ensure\n// ",
            "```cpp\n// In the template specialization for trivially copyable payloads exceeding\n// 64 bytes, passing values inline rather than via arena indices tends to\n// ",
            "```cpp\n// Why we rejected std::atomic_ref over unaligned mmap slabs:\n// On ARM64 LSE hardware, splitting an atomic CAS across a page boundary causes\n// ",
            "```cpp\n// TODO(perf): Before shipping this lock-free work-stealing deque to production,\n// add a stress test covering the exact interleaving where\n// ",
        ],
    },
    {
        "doc_id": 3,
        "slug": "code_rust_async_arena_4k",
        "domain": "systems_code",
        "target_ctx": 4096,
        "title": "Rust Zero-Copy Slab Allocator, Pin Projections, and Work-Stealing Async Runtime",
        "topic_family": "rust_systems",
        "tails": [
            "```rust\n/// Safety invariant for `SlabGuard<'a, T>`:\n/// Dropping a pinned future while an io_uring submission referencing its stack\n/// buffer is still in flight would immediately cause\n/// ",
            "```rust\n// Architectural note on cooperative preemption in our Tokio-style executor:\n// If a CPU-bound parser runs inside an async task without yielding a budget,\n// neighboring latency-sensitive streams experience\n// ",
            "```rust\n// Refactoring proposal for the bump-allocated request arena:\n// Rather than resetting the entire chunk only after every single response\n// drains, we can reclaim memory earlier by\n// ",
            "```rust\n// Subtle borrow-checker lesson from implementing a self-referential SSE parser:\n// Storing byte offsets instead of direct `&'a str` slices inside the state enum\n// makes the struct `Unpin`, at the minor cost of\n// ",
            "```rust\n// Concurrency audit of `AtomicU64` packed generation counters:\n// Because we allocate 20 bits to the slot index and 44 bits to the ABA tag,\n// wraparound cannot occur unless a single slot recycles\n// ",
            "```rust\n// Backpressure policy for multiplexed HTTP/2 client channels:\n// When the outbound write queue exceeds its high-water mark, the cleanest way\n// to propagate flow control upstream without deadlocking is to\n// ",
            "```rust\n// Profiling note on `Arc<RwLock<HashMap<K, V>>>` in the KV prefix index:\n// Even though lookups are 98% read-only, cache-line bouncing on the reader\n// counter saturates interconnect bandwidth once concurrency passes\n// ",
            "```rust\n// Postmortem takeaway from the panic inside `Drop::drop` during unwind:\n// Never assume a cancellation token fires cleanly when a client resets the TCP\n// socket; instead, the slot destructor should always\n// ",
        ],
    },
    {
        "doc_id": 4,
        "slug": "math_spectral_cheeger_4k",
        "domain": "math_physics",
        "target_ctx": 4096,
        "title": "Spectral Graph Theory, Cheeger Inequalities, and Rapid Mixing of Reversible Markov Chains",
        "topic_family": "spectral_math",
        "tails": [
            "Remark 4.2. Although the normalized Laplacian eigenvalue gap directly bounds the worst-case conductance of the graph, the quadratic loss in Cheeger's inequality becomes tight specifically when the underlying graph resembles",
            "In proving rapid mixing for the Glauber dynamics on sparse expander families, relying solely on the spectral gap yields a logarithmic factor in the stationary minimum probability, which can often be sharpened by passing to",
            "Observe that the discrete co-area formula converts the Rayleigh quotient of a test vector into an integral over level sets; however, this step fails to preserve tightness if the eigenfunction",
            "When extending the expander mixing lemma from regular graphs to irregular weighted networks with heavy-tailed degree distributions, one must normalize the adjacency operator carefully because otherwise",
            "Consider a lazy random walk on a finite Cayley graph whose generating set is symmetric but not closed under conjugation. Comparing its total variation mixing time to the spectral relaxation time reveals that",
            "To rule out metastable bottlenecks in high-dimensional log-concave sampling, geometric conductance arguments typically combine a localization lemma with",
            "Suppose two finite Markov kernels share the same stationary distribution and identical second-largest eigenvalues, yet display markedly different cutoff profiles. The primary spectral quantity that distinguishes them is",
            "Finally, when discretizing a continuous Langevin diffusion into a Metropolis-adjusted Markov chain, the spectral gap of the discrete kernel degrades sharply unless the step size scales with",
        ],
    },
    {
        "doc_id": 5,
        "slug": "math_statmech_rg_4k",
        "domain": "math_physics",
        "target_ctx": 4096,
        "title": "Statistical Mechanics, Renormalization Group Flows, and Mean-Field Breakdown Near Criticality",
        "topic_family": "physics_statmech",
        "tails": [
            "Below the upper critical dimension d = 4, Gaussian fluctuations around the saddle-point order parameter diverge in the infrared, meaning that Landau mean-field theory mispredicts",
            "In Wilson's momentum-shell renormalization group procedure, integrating out high-wavenumber modes generates an infinite tower of higher-order couplings, yet near a fixed point only a handful survive because",
            "Comparing the two-dimensional Ising model with the continuous O(2) XY model illustrates the Mermin-Wagner theorem starkly: while no true long-range order survives at finite temperature in the XY case, the system still undergoes",
            "When extracting critical exponents from finite-size Monte Carlo lattices using Binder cumulant crossings, systematic drift in the estimated critical temperature typically arises from",
            "In disordered spin glasses with frustrated random couplings, naive replica symmetry fails below the de Almeida-Thouless line because the free-energy landscape fractures into",
            "Near a first-order phase transition, hysteresis loops observed in finite-rate cooling experiments do not reflect equilibrium thermodynamics; instead, their width is governed by",
            "The fluctuation-dissipation theorem links linear response susceptibilities directly to equilibrium two-point correlation functions, but breaks down dramatically in aging glassy systems where",
            "From a field-theoretic standpoint, universality across chemically unrelated fluids and uniaxial ferromagnets is ultimately explained by the fact that",
        ],
    },
    {
        "doc_id": 6,
        "slug": "dialogue_incident_triage_4k",
        "domain": "tool_dialogue",
        "target_ctx": 4096,
        "title": "Multi-Turn Production Incident Triage: Kubernetes OOMKills, Connection Pool Exhaustion, and SQL Locks",
        "topic_family": "incident_dialogue",
        "tails": [
            "Assistant: Reviewing the `pg_stat_activity` snapshot alongside the p99 gateway latency jump at 14:18 UTC, the most likely causal chain is that",
            "Assistant: Before we blindly scale the API deployment from 12 to 36 replicas, there is a serious risk that adding more pods will actually",
            "Assistant: Looking at the kernel dmesg trace and cgroup memory.stat counters returned by the node tool, the pods are not leaking heap memory directly; rather, they are being OOM-killed because",
            "Assistant: Based on the git diff from commit `8f2c19a` and the query execution plan, we can resolve the lock contention safely without downtime by",
            "Assistant: To confirm whether the retry storm is originating from the mobile SDK or the internal webhook worker, the next diagnostic command we should run is",
            "Assistant: While rolling back the migration would restore write throughput immediately, we first need to verify whether any downstream consumers have already",
            "Assistant: Notice the discrepancy between the Prometheus `http_request_duration_seconds` histogram and the actual client-observed timeouts: this gap usually indicates",
            "Assistant: For the post-incident action items, the single highest-priority guardrail that would have prevented this outage from cascading is",
        ],
    },
    {
        "doc_id": 7,
        "slug": "analysis_semi_yield_4k",
        "domain": "analytical_summary",
        "target_ctx": 4096,
        "title": "Advanced-Node Semiconductor Packaging Yield, CoWoS Interposer Constraints, and HBM Thermal Economics",
        "topic_family": "semiconductor_analysis",
        "tails": [
            "Synthesizing wafer-sort defect densities with known-good-die assembly losses, the financial model shows that shifting from monolithic reticles to a dual-die bridge architecture improves gross margin primarily when",
            "Even if front-end EUV lithography capacity expands on schedule over the next six quarters, actual accelerator shipment volume will remain tightly constrained by",
            "From a datacenter total-cost-of-ownership perspective, upgrading from air-cooled racks to direct-to-chip liquid manifolds pays back its capital premium fastest in deployments where",
            "Comparing stacked HBM3E modules against wide-bus LPDDR5X unified memory pools reveals a sharp economic crossover: for interactive low-batch inference workloads, the decisive metric becomes",
            "A key risk buried in the supplier sensitivity table is that test-floor burn-in time grows nonlinearly with die count, meaning a modest dip in interposer warpage yield could",
            "Regulatory export controls and regional fab subsidies have reshaped capital allocation across foundries, yet seasoned analysts caution that replicating mature packaging ecosystems takes longer because",
            "When modeling depreciation schedules for frontier inference clusters, assuming a static five-year useful life overstates net present value whenever",
            "Overall, the board memo recommends deferring long-term take-or-pay substrate commitments until the engineering qualification team resolves",
        ],
    },
    # --- 8 x 16K Context Documents (docs 8..15 -> 64 positions) ---
    {
        "doc_id": 8,
        "slug": "prose_compiler_polyhedral_16k",
        "domain": "technical_prose",
        "target_ctx": 16384,
        "title": "Polyhedral Loop Optimization, Register Pressure Balancing, and MLIR Codegen for Heterogeneous Accelerators",
        "topic_family": "compiler_arch",
        "tails": [
            "Across all sixteen benchmark kernels in the compiler evaluation suite, aggressive loop tiling improved L1 cache hit rates substantially, yet end-to-end execution slowed down whenever",
            "When lowering high-level tensor contractions through MLIR's affine and vector dialects onto custom matrix instructions, preserving exact aliasing metadata matters most because",
            "Graph-coloring register allocators assume relatively uniform spill costs, an assumption that breaks down on GPU architectures where exceeding a hardware register threshold",
            "In designing a cost model for automatic operator fusion, purely static FLOP-to-byte heuristics frequently pick suboptimal schedules because they ignore",
            "One recurring maintenance hazard in pattern-based peephole rewriters is phase-ordering sensitivity: applying algebraic simplification before layout canonicalization can inadvertently",
            "To guarantee bit-exact reproducibility across debug and release builds without crippling vectorization, numerical compilers typically restrict floating-point reassociation unless",
            "Dynamic shape specialization eliminates guard overhead for common batch sizes, but compiling an unbounded number of JIT variants rapidly introduces",
            "Looking ahead to next-generation heterogeneous accelerators with asynchronous DMA engines, the most important abstraction still missing from mainstream IRs is",
        ],
    },
    {
        "doc_id": 9,
        "slug": "prose_llm_serving_16k",
        "domain": "technical_prose",
        "target_ctx": 16384,
        "title": "Disaggregated Prefill-Decode Serving, Radix KV Prefix Caching, and Speculative Verification Under SLOs",
        "topic_family": "llm_serving",
        "tails": [
            "In mixed-workload production clusters serving both short chat turns and 128K-token code repositories, colocating chunked prefill with latency-sensitive decode batches creates head-of-line blocking unless",
            "While tree-structured radix prefix caches dramatically cut time-to-first-token for multi-turn agent trajectories, naive LRU eviction policies perform poorly under heavy concurrency because",
            "Speculative decoding with lightweight draft models delivers large speedups at batch size one, yet its net benefit erodes rapidly at high concurrency once the target model becomes",
            "Enforcing strict JSON schemas via finite-state grammar masks during speculative verification introduces a subtle architectural challenge: if the draft model proposes tokens without consulting the grammar state, then",
            "Quantizing the key-value cache from BF16 to 8-bit or 4-bit formats doubles effective concurrency headroom, but needle-in-a-haystack evaluations consistently degrade if the implementation fails to",
            "When clients cancel streaming requests mid-generation due to upstream timeouts, failing to immediately abort in-flight speculative batches wastes GPU cycles and risks",
            "Separating prefill workers from decode workers over RDMA eliminates interference jitter, though the extra KV-transfer hop only pays for itself when the average prompt length exceeds",
            "Under strict goodput SLOs combining both TTFT and inter-token latency targets, the scheduler's admission controller should prioritize",
        ],
    },
    {
        "doc_id": 10,
        "slug": "code_python_compiler_16k",
        "domain": "systems_code",
        "target_ctx": 16384,
        "title": "Python Byte-Level BPE Tokenizer, Incremental Grammar Automaton, and Streaming SSE Framing Engine",
        "topic_family": "python_systems",
        "tails": [
            "```python\n# Subtle correctness bug we uncovered in incremental UTF-8 streaming:\n# A single 4-byte emoji can be split across two consecutive BPE tokens,\n# so decoding token-by-token without carrying trailing incomplete bytes produces\n# ",
            "```python\n# Performance note on precomputing token-level bitmasks for JSON Schema:\n# Rather than re-walking the NFA over all 129,280 vocabulary entries on every\n# decode step, we cache accepted token bitsets per DFA state and\n# ",
            "```python\n# Edge case in DeepSeek tool-call stream parsing:\n# When the model switches from reasoning mode into a parallel tool-call block,\n# buffering partial marker prefixes is essential so the parser never\n# ",
            "```python\n# Numerical stability note in log-probability KL divergence comparison:\n# Computing exp(lp_ref) * (lp_ref - lp_cand) over a truncated top-K list\n# without folding the remaining tail probability mass can\n# ",
            "```python\n# Asyncio backpressure lesson from our 10,000-client load generator:\n# Spawning all coroutines eagerly with asyncio.gather() allocates every prompt\n# string upfront; using a bounded worker pool instead keeps RSS\n# ",
            "```python\n# Determinism audit for seeded benchmark prompt synthesis:\n# Python's built-in hash() is salted per process via PYTHONHASHSEED,\n# so any reproducible test harness must instead derive per-item seeds using\n# ",
            "```python\n# Why our safetensors header patcher verifies `len(new_raw) <= old_len`:\n# On APFS volumes, modifying only the leading JSON header inside a copy-on-write\n# clone avoids duplicating multi-gigabyte tensor payloads, whereas growing the header\n# ",
            "```python\n# Careful exception handling when measuring inter-token latency over SSE:\n# If the server flushes multiple speculative tokens inside one TCP segment,\n# naively dividing chunk arrival gaps without inspecting token counts will\n# ",
        ],
    },
    {
        "doc_id": 11,
        "slug": "code_cpp_kv_engine_16k",
        "domain": "systems_code",
        "target_ctx": 16384,
        "title": "C++/Zig Paged KV Cache Manager, Reference-Counted Prefix Blocks, and Metal Command-Buffer Ring",
        "topic_family": "kv_engine_code",
        "tails": [
            "```cpp\n// Critical isolation invariant in PagedKvAllocator::allocate_block():\n// Whenever a recycled physical KV page is assigned to a newly admitted slot,\n// stale key/value entries beyond the slot's logical sequence position must\n// ",
            "```cpp\n// Memory leak postmortem from aborted SSE streams:\n// If a request disconnects between prefill submission and the first decode step,\n// decrementing the prefix-block refcount must happen on the scheduler thread so\n// ",
            "```cpp\n// Why batched attention requires jagged sequence-length metadata:\n// Packing a 16K-token continuation alongside a 32-token chat slot in one batch\n// causes severe threadgroup load imbalance unless the kernel\n// ",
            "```cpp\n// Guardrail for precompiled Metal graph replay across variable batch sizes:\n// Reusing a captured command graph when the active slot mask changes is only\n// valid if all dynamic tensor offsets and attention masks are\n// ",
            "```cpp\n// Note on SSD-streamed Engram lookup tables with LRU host caching:\n// Issuing synchronous pread() calls inside the GPU submission loop stalls the\n// entire decode step; prefetching candidate n-gram rows asynchronously allows\n// ",
            "```cpp\n// Precision audit for MXFP8 block-scale expansion (32x32 -> per-row 1x32):\n// Because every E8M0 byte encodes an exact power-of-two exponent with zero\n// mantissa rounding, duplicating each block scale across 32 rows preserves\n// ",
            "```cpp\n// Subtle deadlock scenario in multi-slot continuous batching:\n// When every active slot is simultaneously paused waiting for additional KV pages\n// and the free-page list hits zero, the scheduler must resolve the deadlock by\n// ",
            "```cpp\n// Diagnostic check added after investigating intermittent NaN logits at 64K:\n// Before running the final softmax over the vocabulary projection, clamping or\n// checking for non-finite attention accumulators immediately catches\n// ",
        ],
    },
    {
        "doc_id": 12,
        "slug": "math_convex_mirror_16k",
        "domain": "math_physics",
        "target_ctx": 16384,
        "title": "Convex Optimization, Mirror Descent, Bregman Divergences, and Stochastic Variance Reduction",
        "topic_family": "convex_opt",
        "tails": [
            "Theorem 7.4 demonstrates why entropic mirror descent outperforms Euclidean projected gradient descent on the high-dimensional probability simplex: replacing the L2 norm with the L1 geometry reduces the dimension dependence from",
            "In analyzing non-smooth composite objectives with proximal splitting, Nesterov acceleration does not automatically preserve monotonicity of function values, which in practice leads to oscillatory behavior unless",
            "When the stochastic gradient oracle exhibits heavy-tailed noise with unbounded variance, standard sub-Gaussian concentration bounds collapse and convergence guarantees require modifying the update step via",
            "The three-point Bregman identity plays the exact role that the law of cosines plays in Euclidean proofs; specifically, telescoping the per-iteration inequality cancels the inner-product cross terms and isolates",
            "Extending variance-reduced methods such as SVRG or SARAH from strongly convex finite-sum objectives to non-convex neural landscapes faces a practical obstacle: computing periodic full-batch gradients becomes prohibitive when",
            "Under Polyak-Lojasiewicz geometry, global linear convergence survives even in the absence of convexity, provided that the smoothness constant and step size satisfy",
            "Comparing primal-dual hybrid gradient methods against augmented Lagrangian solvers on large-scale constrained optimal transport problems shows that step-size conditioning degrades sharply whenever",
            "Finally, in online convex optimization against an adaptive adversary, achieving optimal regret without prior knowledge of the time horizon or gradient norm typically relies on",
        ],
    },
    {
        "doc_id": 13,
        "slug": "math_info_theory_16k",
        "domain": "math_physics",
        "target_ctx": 16384,
        "title": "Information Theory, Pinsker and Fano Inequalities, Rate-Distortion Bounds, and Hypothesis Testing",
        "topic_family": "info_theory",
        "tails": [
            "By Pinsker's inequality, controlling the Kullback-Leibler divergence between a lossless reference model and a quantized candidate automatically upper-bounds total variation distance, although for sharp distributions with high certainty this bound can be",
            "In proving minimax lower bounds for high-dimensional density estimation via Fano's method, constructing a packing set with small pairwise KL divergence but large parameter separation requires balancing",
            "Unlike symmetric metrics such as Jensen-Shannon or Hellinger distance, forward KL divergence D_KL(P || Q) heavily penalizes mode dropping, meaning that assigning near-zero probability under Q to an event supported by P causes",
            "In Shannon's rate-distortion framework, the Blahut-Arimoto algorithm iteratively minimizes mutual information subject to an expected distortion constraint, yet for continuous sources with non-quadratic losses the main bottleneck is",
            "According to the Chernoff-Stein lemma, the optimal error exponent for asymmetric binary hypothesis testing at fixed type-I error equals the KL divergence between the two hypotheses, which implies that",
            "The data processing inequality guarantees that applying any deterministic or stochastic post-processing channel cannot increase mutual information or f-divergences; consequently, grouping tail vocabulary tokens into a single residual bucket yields",
            "When estimating Shannon entropy from finite samples in the undersampled regime where alphabet size rivals sample count, the naive plug-in empirical estimator systematically underestimates true entropy because",
            "In universal lossless compression, the redundancy of an adaptive arithmetic coder relative to the true source entropy rate is governed primarily by",
        ],
    },
    {
        "doc_id": 14,
        "slug": "dialogue_agent_refactor_16k",
        "domain": "tool_dialogue",
        "target_ctx": 16384,
        "title": "Multi-Turn Autonomous Coding Agent Session: Cross-Repo Refactoring, CI Failure Analysis, and Rollout",
        "topic_family": "agent_dialogue",
        "tails": [
            "Assistant: I finished reading the failing CI trace from `test_streaming_tools.py` and cross-referenced it with the router diff. The regression happens specifically when",
            "Assistant: Before we touch the tokenizer or the streaming SSE parser, let's narrow down the fault boundary by checking whether",
            "Assistant: The benchmark artifact shows p50 latency stayed flat while p99 doubled after enabling concurrent requests. Based on the mutex contention profile, the cleaner fix is to",
            "Assistant: Rather than adding a blanket retry wrapper around the database client—which could worsen load during partial failures—I suggest we",
            "Assistant: Looking at the schema validator output for the three failing JSON fixtures, the discrepancy isn't in the model's generated tokens at all; instead, our parser",
            "Assistant: If we want zero-downtime migration between the v1 and v2 checkpoint index formats, the backward-compatible deployment sequence should first",
            "Assistant: One subtle edge case I spotted in the cancellation handler is that an abruptly closed socket leaves the worker coroutine waiting on",
            "Assistant: Everything in the unit suite passes now, so before we open the pull request the only remaining verification step I want to run is",
        ],
    },
    {
        "doc_id": 15,
        "slug": "analysis_grid_biostat_16k",
        "domain": "analytical_summary",
        "target_ctx": 16384,
        "title": "Grid-Scale Energy Storage Thermodynamics, Clinical Trial Adaptive Designs, and Systemic Risk Synthesis",
        "topic_family": "scientific_analysis",
        "tails": [
            "Evaluating four-hour lithium-iron-phosphate installations against multi-day iron-air storage across seasonal wind droughts shows that capacity value hinges far more on",
            "In adaptive phase-III clinical trials employing interim futility analyses, inflating the type-I error rate is avoided only when the alpha-spending function strictly accounts for",
            "When reconciling conflicting observational cohort studies with randomized controlled trial outcomes, the largest share of residual disagreement frequently stems from",
            "Modeling grid frequency stability under eighty-percent inverter-based renewable penetration reveals that synthetic inertia cannot substitute for synchronous condensers unless",
            "Across the meta-analysis of twelve multicenter trials, subgroup heterogeneity remained stubbornly high even after stratifying by dosage, suggesting that an unmeasured confounder such as",
            "From a thermodynamic lifecycle perspective, round-trip efficiency tells only half the story for grid storage; once curtailment hours exceed fifteen percent of annual generation, capital cost per kilowatt-hour",
            "Regulatory review boards increasingly scrutinize surrogate biomarkers in accelerated approval pathways because historical follow-up data repeatedly showed that",
            "Taken together, the cross-disciplinary evidence points toward a pragmatic policy conclusion: rather than optimizing exclusively for average-case efficiency, resilient infrastructure planning must",
        ],
    },
]


# Curated, rich, non-repetitive prose/code/math/dialogue building blocks per topic family.
# Combined with deterministic seeded topic/parameter selection so each 4K or 16K body reads
# like authentic long-form technical writing without degenerate template-tail repetition.
TOPIC_PARAGRAPHS: dict[str, list[str]] = {
    "gpu_arch": [
        "Modern unified-memory accelerators reshape the classical roofline trade-off between arithmetic throughput and off-chip memory traffic. Rather than staging activations over a narrow peripheral bus, compute units and host cores observe a coherent physical pool, yet cache locality across threadgroups and SLC slices still determines whether a wide matrix multiplication runs compute-bound or memory-bound.",
        "When executing mixed-precision linear projections with FP8 or MXFP4 weights and BF16 activations, scale metadata alignment matters almost as much as raw weight compression. A 32-element block exponent stored in UE8M0 format adds only a quarter-bit per parameter, avoiding mantissa rounding completely while fitting cleanly into SIMD lane broadcasts.",
        "Asynchronous command encoding hides host dispatch overhead only while the CPU stays ahead of the GPU completion queue. Under small-batch autoregressive decode, launching dozens of tiny elementwise kernels per layer exposes driver submission jitter unless norms, residual hyper-connections, and projections are fused into coherent multi-stage launches.",
        "Wide attention prefills behave very differently from single-token decode steps. At sequence lengths above sixteen thousand tokens, flash-style tiling keeps attention scores resident in threadgroup SRAM, converting quadratic memory traffic into linear reads while stressing register file pressure across concurrent simdgroups.",
        "Mixture-of-Experts routing introduces dynamic sparsity that challenges static work partitioning. Token-grouped gathers must balance expert load skew against memory coalescing; sorting tokens by routed expert IDs turns scattered reads into contiguous GEMM tiles, though the sorting and scatter passes themselves must remain lightweight.",
        "Thermal governance on compact desktop workstations enforces sustained package power envelopes rather than brief burst clocks. Observing sustained GPU busy ratios alongside die temperatures and fan RPM demonstrates whether a kernel schedule maintains steady throughput across multi-hour evaluation sweeps without inducing swap activity.",
        "Memory allocator fragmentation poses a quieter hazard than peak allocation size. Reclaimable buffer pools prevent repeated OS page faults, yet an unbounded cache cap can crowd out resident weights or trigger host page compression when large prefill workspaces momentarily surge.",
        "Hardware matrix units such as Apple10 Metal 4.1 NAX achieve peak utilization on tile shapes divisible by their native instruction footprint. Tail tiles along odd hidden dimensions or tiny decode batch widths benefit from specialized skinny-GEMV paths that stream weights at near-full LPDDR5X bandwidth.",
    ],
    "distributed_systems": [
        "Replicated state machines built around leader-based consensus achieve strong consistency by total-ordering client commands through a quorum log before applying them to deterministic state. In practice, operational stability depends heavily on isolating heartbeats from bulky payload replication so transient disk stalls do not trigger spurious leader elections.",
        "Modern NVMe SSDs expose deep internal parallelism across multiple flash channels and die planes, yet legacy synchronous flush loops serialize completions unnecessarily. Group-commit batching amortizes write-barrier latency across dozens of concurrent transactions, preserving durability while sustaining high IOPS.",
        "Compaction storms in log-structured merge trees illustrate how background maintenance competes directly with foreground latency SLOs. When level-zero files accumulate faster than compaction threads can merge them, read amplification escalates and write stalls propagate back to upstream callers.",
        "Distributed tracing across microservice meshes consistently exposes fan-out amplification: a single user request that fans out across twenty backend shards inherits the maximum tail latency of all twenty nodes, turning a one-percent per-node hiccup into an eighteen-percent end-to-end slowdown.",
        "Clock synchronization protocols such as PTP and chrony bound physical clock skew within tight tolerances on healthy datacenter fabrics, but hardware crystal drift and asymmetric routing delays still force consensus engineers to treat physical timestamps as uncertainty intervals rather than exact points.",
        "Network congestion control interacts subtly with RPC framing. Head-of-line blocking inside multiplexed TCP streams can stall lightweight health probes behind bulk state transfers, motivating separate transport priorities or bounded per-stream flow control windows.",
        "Idempotency keys and monotonic fencing tokens protect storage backends against duplicate retries when clients time out after a commit succeeds on the server but before the acknowledgment traverses the network.",
        "Chaos testing under realistic packet drop, disk latency injection, and abrupt process termination uncovers recovery invariants that unit tests miss—especially around partial log truncation, stale term numbers, and half-open socket cleanup.",
    ],
    "cpp_systems": [
        "```cpp\nstruct alignas(128) PaddedCounter {\n    std::atomic<uint64_t> value{0};\n    uint64_t cached_peer{0};\n};\n\n// Separating producer and consumer indices onto distinct 128-byte boundaries\n// prevents cache-line ping-pong on Apple Silicon L2 coherent clusters.\n```",
        "```cpp\ntemplate <typename T, size_t Capacity>\nclass BoundedRing {\n    static_assert((Capacity & (Capacity - 1)) == 0, \"power of two required\");\n    alignas(128) std::atomic<size_t> head_{0};\n    alignas(128) std::atomic<size_t> tail_{0};\n    std::array<std::aligned_storage_t<sizeof(T), alignof(T)>, Capacity> slots_;\npublic:\n    bool try_push(T&& item) noexcept;\n    bool try_pop(T& out) noexcept;\n};\n```",
        "```cpp\n// Acquire-release pairing guarantees that all writes into slot[idx] become\n// visible to the consumer before it observes the updated sequence number.\nuint64_t seq = slot.sequence.load(std::memory_order_acquire);\nif (static_cast<int64_t>(seq - pos) == 0) {\n    if (enqueue_pos_.compare_exchange_weak(\n            pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed)) {\n        slot.construct(std::forward<Args>(args)...);\n        slot.sequence.store(pos + 1, std::memory_order_release);\n        return true;\n    }\n}\n```",
        "```cpp\n// Epoch-based reclamation defers freeing retired nodes until every active\n// reader thread has advanced past the retirement epoch.\nstruct RetiredNode {\n    void* ptr;\n    void (*deleter)(void*);\n    uint64_t retire_epoch;\n};\n```",
        "```cpp\n// Arena-backed scatter-gather I/O avoids per-request heap churn under high QPS.\nstruct IoSlice {\n    const std::byte* base;\n    uint32_t length;\n    uint32_t flags;\n};\n```",
        "```cpp\n// Explicit exponential backoff with hardware yield hints reduces bus contention\n// when multiple worker threads compete for a hot atomic tail pointer.\ninline void cpu_relax_backoff(uint32_t& spins) noexcept {\n    for (uint32_t i = 0; i < spins; ++i) {\n#if defined(__aarch64__)\n        asm volatile(\"yield\" ::: \"memory\");\n#endif\n    }\n    spins = std::min(spins << 1, 64u);\n}\n```",
    ],
    "rust_systems": [
        "```rust\n#[repr(align(128))]\npub struct CachePadded<T> {\n    inner: T,\n}\n\nimpl<T> CachePadded<T> {\n    pub const fn new(inner: T) -> Self { Self { inner } }\n}\n```",
        "```rust\n/// Generation-tagged slab handle preventing ABA hazards across async cancellations.\n#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]\npub struct SlotKey {\n    packed: u64,\n}\n\nimpl SlotKey {\n    pub const fn new(index: u32, gen: u32) -> Self {\n        Self { packed: ((gen as u64) << 20) | ((index as u64) & 0xFFFFF) }\n    }\n    pub const fn index(self) -> usize { (self.packed & 0xFFFFF) as usize }\n    pub const fn generation(self) -> u32 { (self.packed >> 20) as u32 }\n}\n```",
        "```rust\npub struct BudgetedPoll<F> {\n    future: F,\n    remaining_polls: u16,\n}\n\n// Tracking cooperative yield budgets prevents long-running decode parsers\n// from starving timer wheels and socket readiness notifications.\n```",
        "```rust\npub enum FrameState {\n    Header { buf: Vec<u8>, scanned: usize },\n    ChunkSize { remaining: usize },\n    ChunkBody { remaining: usize, total_seen: usize },\n    Done,\n}\n```",
        "```rust\n// Using `Pin<&mut Self>` enforces address stability for intrusive waiter nodes\n// linked into an async semaphore's wait queue across `.await` suspension points.\nstruct WaiterNode {\n    waker: Option<std::task::Waker>,\n    notified: bool,\n    _pinned: std::marker::PhantomPinned,\n}\n```",
        "```rust\n// Scoped telemetry guard ensures slot metrics are reconciled even if a worker\n// task exits early via cancellation or panic unwind.\nstruct SlotLeaseGuard<'a> {\n    active_slots: &'a std::sync::atomic::AtomicUsize,\n}\nimpl Drop for SlotLeaseGuard<'_> {\n    fn drop(&mut self) {\n        self.active_slots.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);\n    }\n}\n```",
    ],
    "spectral_math": [
        "Let G = (V, E, w) be a finite connected undirected graph with positive edge weights and diagonal degree matrix D. The normalized Laplacian L = I - D^{-1/2} A D^{-1/2} is symmetric positive semidefinite with trivial eigenvalue lambda_1 = 0 corresponding to the vector D^{1/2} 1. Its second smallest eigenvalue lambda_2 encodes global connectivity and governs the asymptotic decay of non-stationary modes.",
        "Define the conductance of a nonempty subset S subset V by phi(S) = w(S, V \\ S) / min(vol(S), vol(V \\ S)), where vol(S) sums vertex degrees inside S. Cheeger's discrete inequality establishes the two-sided sandwich lambda_2 / 2 <= phi(G) <= sqrt(2 * lambda_2), linking a purely combinatorial cut quantity to a linear-algebraic spectral invariant.",
        "For a reversible Markov chain with transition matrix P and stationary measure pi, the Dirichlet form E(f, f) = (1/2) sum_{x,y} pi(x) P(x, y) (f(x) - f(y))^2 measures the local roughness of a function f relative to its variance Var_pi(f). Minimizing this ratio over non-constant functions recovers the spectral gap gamma = 1 - lambda_2(P).",
        "Higher-order Cheeger inequalities extend this relationship to k-way graph partitions: the k-th smallest eigenvalue lambda_k controls the minimum conductance achievable across k disjoint vertex clusters, up to polylogarithmic factors in k. This explains why spectral clustering successfully recovers well-separated communities whenever a pronounced eigengap appears.",
        "In the study of cutoff phenomena, total variation distance to stationarity stays near unity for almost the entire mixing time before plunging abruptly over a narrow window. Establishing sharp cutoff requires controlling not just the second eigenvalue, but also the multiplicity and L-infinity structure of low-lying eigenfunctions.",
        "Log-Sobolev inequalities replace the variance in the Poincare inequality with the relative entropy Ent_pi(f^2) = E_pi[f^2 log(f^2 / E_pi[f^2])]. Because entropy penalizes sharp spikes more strongly than L2 variance, a positive log-Sobolev constant yields doubly logarithmic dependence on the initial state distribution.",
    ],
    "physics_statmech": [
        "Consider a d-dimensional lattice spin system governed by a short-range Hamiltonian with local coupling J and external field h. Near a continuous phase transition, the correlation length xi diverges as |T - T_c|^{-nu}, rendering microscopic lattice spacings irrelevant to macroscopic critical exponents.",
        "In the Landau-Ginzburg-Wilson continuum description, the coarse-grained free energy functional expands in powers of the order parameter field phi(x) and its spatial gradients: F[phi] = int d^d x [ (1/2)|grad phi|^2 + (r/2) phi^2 + (u/4!) phi^4 ]. Mean-field minimization sets grad phi = 0 and yields classical exponents beta = 1/2, gamma = 1, and nu = 1/2.",
        "The Ginzburg criterion compares the magnitude of order-parameter fluctuations integrated over one correlation volume against the squared mean-field expectation value. Above four spatial dimensions fluctuations remain subdominant all the way to criticality, whereas below four dimensions they reshape the scaling exponents through nontrivial fixed points.",
        "Under Kadanoff block-spin decimation and Wilson's momentum-shell integration, couplings flow according to nonlinear beta functions dg_i / d(ln b) = y_i g_i + O(g^2). Eigenvalues y_i > 0 identify relevant perturbations that must be tuned to reach criticality, while negative eigenvalues correspond to irrelevant operators that decay exponentially along the flow.",
        "In two-dimensional systems with continuous U(1) symmetry, spin-wave excitations destroy algebraic stability of uniform alignment at any nonzero temperature, yet topological vortex-antivortex pairs bind below the Berezinskii-Kosterlitz-Thouless temperature, producing a line of critical phases with power-law correlations.",
        "Non-equilibrium statistical mechanics generalizes equilibrium detailed balance through fluctuation theorems such as Jarzynski's equality and Crooks' relation, linking work distributions along irreversible driving protocols directly to equilibrium free-energy differences.",
    ],
    "incident_dialogue": [
        "User: We're seeing p99 latency on the checkout-api jump from 85 ms to 11.4 seconds starting at 14:17 UTC, and three worker pods restarted with exit code 137.\nTool[kubectl_pods]: `{\"namespace\":\"prod-payments\",\"oom_killed\":3,\"restarts_15m\":7,\"cpu_throttled_pct\":4.2,\"rss_mb\":[3910,3980,4012]}`\nAssistant: CPU throttling is minimal, so this isn't compute starvation. Let's inspect PostgreSQL active locks and connection pool saturation around 14:17 UTC.",
        "Tool[pg_stat_activity]: `{\"total_conns\":248,\"max_conns\":250,\"active\":41,\"idle_in_transaction\":182,\"waiting_on_lock\":37,\"oldest_tx_age_s\":412,\"blocked_query\":\"UPDATE ledger_accounts SET balance = balance + $1 WHERE id = $2\"}`\nUser: Why are 182 connections sitting `idle in transaction`? We didn't change the connection pool timeout.\nAssistant: An elevated count of `idle in transaction` sessions combined with lock waits on `ledger_accounts` typically indicates an application code path holding an open DB transaction across an external RPC or unhandled exception.",
        "Tool[git_log_recent]: `[{\"sha\":\"8f2c19a\",\"author\":\"ci-deploy\",\"time\":\"14:11 UTC\",\"msg\":\"feat(ledger): emit audit webhook inline before commit\"},{\"sha\":\"4a91d02\",\"time\":\"11:04 UTC\",\"msg\":\"chore: bump httpx pool keepalive\"}]`\nUser: That commit `8f2c19a` went out six minutes before the alert fired! And our audit webhook endpoint had a minor TLS handshake stall at 14:16.\nAssistant: That lines up cleanly—holding row locks inside a PostgreSQL transaction while awaiting an outbound HTTP webhook turns a brief downstream stall into full pool exhaustion.",
        "Tool[cgroup_mem_stat]: `{\"anon_mb\":1420,\"file_cache_mb\":2490,\"slab_mb\":110,\"limit_mb\":4096,\"pgmajfault\":1842}`\nUser: Wait—why did the pods hit 4096 MB if anonymous heap is only 1.4 GB? Could buffered request bodies or page cache be inflating cgroup usage?\nAssistant: In cgroup v2, active file cache plus buffered multipart payloads count toward `memory.current`; under slow downstream drains, queued HTTP response buffers and temp spool files accumulate rapidly.",
        "Tool[prom_query]: `{\"metric\":\"retry_attempts_total\",\"rate_5m\":1840,\"top_caller\":\"billing-worker-v3\",\"backoff_mode\":\"fixed_250ms\"}`\nUser: The billing worker retries every 250 ms without jitter when checkout-api returns 504! That explains why traffic tripled right after the lock pileup started.",
    ],
    "semiconductor_analysis": [
        "Advanced AI accelerator manufacturing has shifted from a purely lithographic scaling problem to an integrated systems-packaging challenge. As monolithic silicon dies approach the 858 mm^2 EUV reticle limit, sustaining compute density requires stitching multiple compute chiplets and HBM stacks onto silicon interposers or organic redistribution layers.",
        "Yield modeling across multi-chiplet assemblies multiplies defect probabilities across every constituent die and bonding step. Even when individual logic chiplets achieve 75% wafer-sort yield, combining two large logic dies with eight HBM stacks magnifies assembly risk unless rigorous known-good-die screening catches latent infant-mortality defects before final bonding.",
        "Memory bandwidth per dollar diverges markedly between HBM-attached discrete GPUs and wide-bus unified-memory workstations. While HBM stacks excel at dense high-batch matrix workloads with strict latency targets, unified LPDDR5X pools with 512 GiB capacity allow frontier 500B+ parameter sparse MoE models to run resident on a single quiet desktop node without inter-node communication overhead.",
        "Power delivery and thermal density now constrain rack-level deployment economics at least as tightly as silicon cost. Transitioning from 15 kW air-cooled cabinets to 100+ kW liquid-cooled pods requires facility plumbing retrofits, leak-detection telemetry, and revised cooling distribution unit redundancy.",
        "Supply-chain lead times remain asymmetric across substrates, test handlers, and high-layer-count PCBs. Investors tracking foundry capex must separate front-end wafer start capacity from back-end CoWoS and burn-in test bottlenecks that actually gate finished module shipments.",
    ],
    "compiler_arch": [
        "Polyhedral compilation models loop nests as integer polyhedra bounded by affine inequalities, allowing compilers to compose loop interchange, skewing, fusion, and tiling through unified unimodular transformations while preserving exact data-dependence legality.",
        "In MLIR-based code generation stacks, progressive lowering separates algorithmic intent from hardware-specific micro-architecture. High-level `linalg` generic ops preserve reduction semantics long enough to guide bufferization and shared-memory promotion before lowering to target-specific vector and tensor dialects.",
        "Register pressure represents a sharp nonlinear cliff on modern SIMT GPUs. Allocating just two extra 32-bit registers per thread can push a kernel across an occupancy boundary, halving active wave count and exposing long-latency global memory stalls that latency hiding previously masked.",
        "Profile-guided autotuning bridges the gap between analytical cost models and silicon reality. Measuring actual tile shapes, unroll factors, and prefetch distances on the target device exposes cache-bank conflicts and instruction-issue limits that simplified roofline formulas overlook.",
        "Alias analysis and layout propagation determine whether consecutive memory accesses coalesce into full cache-line transactions. Inserting explicit strided-to-contiguous layout conversions at graph boundaries frequently pays back its copy overhead many times over inside inner reduction loops.",
        "Just-in-time specialization accelerates common tensor shapes but introduces cold-start latency and shader-cache bloat. Effective runtimes pair a small set of ahead-of-time generic kernels with targeted warmup of high-frequency shape buckets during server boot.",
    ],
    "llm_serving": [
        "Continuous iteration-level batching replaced static request batching by allowing new prompts to join active decode steps as soon as any running sequence emits an end-of-sequence token. This eliminates wasted padding slots and multiplies hardware utilization under realistic variable-length traffic.",
        "Prefix KV caching exploits the massive prompt overlap inherent in multi-turn conversations, system instructions, and agentic tool trajectories. Indexing cached KV blocks in a prefix tree lets incoming requests reuse already-computed attention states, compressing 512K-token warm TTFT from tens of seconds down to hundreds of milliseconds.",
        "Speculative decoding breaks the sequential memory-bandwidth wall of autoregressive generation by drafting multiple candidate tokens cheaply and verifying them in a single parallel target forward pass. Because verification evaluates exact target probabilities via rejection sampling, properly implemented speculative decoding is mathematically lossless.",
        "Structured generation via constrained finite-state automata guarantees syntactic conformance to JSON schemas or tool-call grammars by masking invalid vocabulary logits before sampling. Integrating grammar masks cleanly with batched speculative verification requires advancing or rolling back automaton states in lockstep with accepted draft prefixes.",
        "Memory management for long-context KV caches must defend against fragmentation and abrupt client disconnects. Paged virtual block tables decouple logical sequence positions from contiguous physical allocations, while strict reference counting ensures aborted streams release their KV pages promptly without leaking wired GPU memory.",
        "Serving Mixture-of-Experts checkpoints with hundreds of billions of parameters introduces unique latency dynamics: decode latency scales with active parameters per token, whereas high batch concurrency activates nearly all experts simultaneously, shifting the bottleneck from weight streaming to batched compute and activation footprint.",
    ],
    "python_systems": [
        "```python\nclass IncrementalUtf8Decoder:\n    \"\"\"Buffers incomplete multibyte UTF-8 sequences across BPE token boundaries.\"\"\"\n    def __init__(self) -> None:\n        self._pending = bytearray()\n\n    def feed(self, raw_bytes: bytes) -> str:\n        self._pending.extend(raw_bytes)\n        valid_end = len(self._pending)\n        # Walk back up to 3 bytes if trailing sequence is incomplete\n        while valid_end > 0 and (len(self._pending) - valid_end) < 4:\n            try:\n                text = self._pending[:valid_end].decode(\"utf-8\")\n                del self._pending[:valid_end]\n                return text\n            except UnicodeDecodeError:\n                valid_end -= 1\n        return \"\"\n```",
        "```python\ndef parse_sse_frame(line: bytes) -> tuple[str, str] | None:\n    if not line or line.startswith(b\":\"):\n        return None\n    if b\":\" in line:\n        field, val = line.split(b\":\", 1)\n        if val.startswith(b\" \"):\n            val = val[1:]\n        return field.decode(\"ascii\", errors=\"replace\"), val.decode(\"utf-8\", errors=\"replace\")\n    return line.decode(\"ascii\", errors=\"replace\"), \"\"\n```",
        "```python\ndef stable_subseed(global_seed: int, *parts: object) -> int:\n    h = hashlib.sha256()\n    h.update(str(global_seed).encode(\"utf-8\"))\n    for p in parts:\n        h.update(b\"\\x1f\")\n        h.update(str(p).encode(\"utf-8\"))\n    return int.from_bytes(h.digest()[:8], \"little\")\n```",
        "```python\ndef collapsed_kl_divergence(ref_lp: dict[str, float], cand_lp: dict[str, float]) -> float:\n    \"\"\"Exact lower-bound KL(P_ref || P_cand) folding non-overlapping tail mass.\"\"\"\n    mass_ref = 0.0\n    mass_cand = 0.0\n    kl = 0.0\n    for tok, lr in ref_lp.items():\n        lc = cand_lp.get(tok)\n        if lc is not None:\n            pr = math.exp(lr)\n            pc = math.exp(lc)\n            mass_ref += pr\n            mass_cand += pc\n            kl += pr * (lr - lc)\n    tail_r = max(1.0 - mass_ref, 0.0)\n    tail_c = max(1.0 - mass_cand, 1e-12)\n    if tail_r > 1e-12:\n        kl += tail_r * math.log(tail_r / tail_c)\n    return max(kl, 0.0)\n```",
        "```python\nasync def bounded_worker_pool(total: int, concurrency: int, worker_fn):\n    queue: asyncio.Queue[int | None] = asyncio.Queue(maxsize=concurrency * 2)\n    async def consumer():\n        while True:\n            idx = await queue.get()\n            if idx is None:\n                queue.task_done()\n                break\n            try:\n                await worker_fn(idx)\n            finally:\n                queue.task_done()\n    tasks = [asyncio.create_task(consumer()) for _ in range(concurrency)]\n    for i in range(total):\n        await queue.put(i)\n    for _ in range(concurrency):\n        await queue.put(None)\n    await asyncio.gather(*tasks)\n```",
    ],
    "kv_engine_code": [
        "```cpp\nstruct KvBlockMeta {\n    uint64_t prefix_hash;\n    uint32_t ref_count;\n    uint32_t token_count;\n    uint64_t last_access_tick;\n    bool pinned;\n};\n```",
        "```cpp\n// Slot lifecycle transitions strictly follow: Free -> Prefill -> Decode -> Draining -> Free.\n// Abrupt client TCP resets transition any active state into Draining so the GPU scheduler\n// retires in-flight Metal command buffers cleanly before recycling KV pages.\nenum class SlotState : uint8_t { Free, Prefill, Decode, Draining };\n```",
        "```cpp\n// Engram host LRU cache keyed by (layer_id, ngram_bucket_id) decouples 196B-parameter\n// raw FP8 lookup tables on NVMe from GPU wired RAM while keeping hot lexical hits sub-millisecond.\nstruct EngramCacheKey {\n    uint16_t layer_id;\n    uint64_t row_index;\n};\n```",
        "```cpp\n// Jagged batch descriptor packs variable-length active slots into a single dispatch\n// without forcing all sequences to pad out to the longest prompt in the wave.\nstruct JaggedBatchDesc {\n    uint32_t num_slots;\n    const uint32_t* kv_lengths;\n    const uint32_t* q_offsets;\n    const uint32_t* block_tables;\n    uint32_t max_blocks_per_slot;\n};\n```",
        "```cpp\n// Precompiled Metal graph capture binds stable indirect buffer addresses so decode steps\n// avoid rebuilding expression graphs and re-encoding identical pipeline state switches.\nstruct PrecompiledDecodeStep {\n    void* graph_handle;\n    uint32_t captured_batch_size;\n    uint64_t topology_fingerprint;\n};\n```",
    ],
    "convex_opt": [
        "Given a closed convex set X and a differentiable strictly convex mirror map psi: X -> R, the Bregman divergence D_psi(x || y) = psi(x) - psi(y) - <grad psi(y), x - y> generalizes squared Euclidean distance to non-Euclidean geometries. When psi is the negative Shannon entropy on the simplex, D_psi recovers the Kullback-Leibler divergence.",
        "Mirror descent updates x_{t+1} = argmin_{x in X} { eta_t <g_t, x> + D_psi(x || x_t) }, matching the step geometry to the dual norm of the gradient oracle. Strong convexity of psi with respect to a norm ||.|| directly controls the quadratic remainder term in the Lyapunov potential.",
        "Smooth convex minimization with L-Lipschitz gradients satisfies the co-coercivity inequality f(y) <= f(x) + <grad f(x), y - x> + (L/2)||y - x||^2. Coupling this upper bound with Nesterov's momentum estimate sequence accelerates convergence from O(1/T) to O(1/T^2), matching the first-order oracle lower bound.",
        "Variance-reduced stochastic gradient methods exploit the finite-sum structure F(x) = (1/n) sum_{i=1}^n f_i(x) by subtracting a correlated control variate evaluated at a periodic anchor snapshot. This drives stochastic gradient variance to zero at the optimum, restoring linear convergence without decaying step sizes.",
        "Primal-dual saddle-point formulations cast constrained optimization min_x max_y f(x) + <Ax, y> - g*(y) as monotone operator inclusions. Extragradient and Chambolle-Pock updates stabilize rotational dynamics that cause naive simultaneous gradient descent-ascent to diverge on bilinear games.",
        "In online learning, Follow-the-Regularized-Leader and Online Mirror Descent achieve O(sqrt(T)) minimax regret against adversarial convex loss sequences. Adaptive regularizers such as AdaGrad adjust per-coordinate curvature dynamically to exploit sparse or anisotropic gradient streams.",
    ],
    "info_theory": [
        "Shannon entropy H(P) = -sum_x P(x) log P(x) quantifies both the minimum average description length of lossless codes and the asymptotic growth rate of typical sets. Relative entropy D_KL(P || Q) = sum_x P(x) log(P(x) / Q(x)) measures the excess coding cost incurred when designing a code for distribution Q while observations actually follow P.",
        "Pinsker's inequality connects relative entropy to total variation distance via TV(P, Q) <= sqrt(D_KL(P || Q) / 2). Because total variation bounds the difference in expectation of any bounded test function, tight KL control guarantees fidelity across arbitrary downstream decoding metrics.",
        "Fano's inequality relates the probability of error in recovering a discrete hypothesis X from a noisy observation Y to the conditional entropy H(X | Y). In high-dimensional statistics, combining Fano's lemma with local packing constructions establishes sharp minimax sample-complexity lower bounds.",
        "Rate-distortion theory generalizes lossless source coding to lossy representations by defining R(D) = min_{p(x_hat|x): E[d(X, X_hat)] <= D} I(X; X_hat). The convexity and monotonicity of R(D) characterize the fundamental frontier between compression bit-rate and reconstruction fidelity.",
        "Large deviations theory, via Sanov's theorem, shows that the probability of observing an empirical distribution Q when sampling i.i.d. from P decays exponentially as exp(-n D_KL(Q || P)). The information projection of P onto a convex constraint set therefore identifies the overwhelmingly most probable rare event.",
        "Strong data processing inequalities quantify how strictly a noisy channel contracts f-divergences relative to the naive bound of unity. Estimating contraction coefficients accurately is central to privacy accounting, differential privacy composition, and Markov chain mixing.",
    ],
    "agent_dialogue": [
        "User: Let's investigate why `test_streaming_tools.py` started flaking after yesterday's continuous-batching merge. Can you inspect the test log and check the router changes?\nTool[read_file]: `{\"file\":\"tests/test_streaming_tools.py\",\"failed_case\":\"test_parallel_required_under_load\",\"error\":\"AssertionError: expected >= 2 tool calls, got 0 (finish_reason=stop)\"}`\nAssistant: The failure specifically hits `tool_choice='required'` under batch load while `tool_choice='auto'` still passes. Let's inspect how grammar masks attach to batched slots.",
        "Tool[grep_code]: `[{\"path\":\"src/host/api/chat.zig\",\"line\":412,\"text\":\"if (req.tool_choice == .required) grammar = buildToolCallGrammar(tools);\"},{\"path\":\"src/host/gpu_thread/scheduler.zig\",\"line\":889,\"text\":\"// Batch group drops grammar slots back to solo decode unless batch_grammar_ok\"}]`\nUser: Wait—if `batch_grammar_ok` isn't set, shouldn't it still enforce the grammar on solo decode? Why did it emit plain text instead?\nAssistant: Good question. Let's check whether the grammar mask is built before or after the thinking prefix closes, and whether the template injects `<think>` when `tool_choice='required'`.",
        "Tool[run_pytest]: `{\"passed\":14,\"failed\":1,\"duration_s\":4.82,\"trace\":\"stream emitted reasoning_content='Let me check...', content='I will look that up.', tool_calls=[]\"}`\nUser: Aha! It entered `<think>`, exited `</think>`, and immediately started prose instead of forcing the tool-call open sentinel.\nAssistant: That confirms the grammar start state was bypassed or dropped when the thinking parser consumed `</think>`. Let's trace the exact state handoff between the reasoning parser and the tool grammar FSM.",
        "Tool[read_metrics]: `{\"c1_p50_ms\":22.1,\"c1_p99_ms\":31.4,\"c32_p50_ms\":48.9,\"c32_p99_ms\":412.7,\"mutex_wait_pct\":29.4}`\nUser: Also look at those p99 numbers at concurrency 32—almost 30% of wall time is spent waiting on `queue_mu`! Why is the HTTP thread holding that lock so long?\nAssistant: Tokenization and prompt-cache prefix hashing appear to be executing inside the critical section instead of preparing immutable prompt vectors before acquiring `queue_mu`.",
    ],
    "scientific_analysis": [
        "Decarbonizing electricity grids beyond seventy percent variable wind and solar penetration exposes multi-timescale balancing needs that short-duration batteries alone cannot solve. Diurnal arbitrage favors high-efficiency lithium chemistries, whereas multi-day winter lulls shift economic preference toward ultra-low-energy-cost chemical or thermal reservoirs.",
        "Modern adaptive clinical trial designs incorporate pre-specified interim looks to stop early for overwhelming efficacy or clear futility, reducing patient exposure to inferior arms. Maintaining rigorous control of familywise type-I error requires exact group-sequential boundaries such as O'Brien-Fleming or Lan-DeMets spending functions.",
        "Causal inference across observational healthcare registries confronts time-varying confounding, immortal-time bias, and informative censoring. Target-trial emulation frameworks mitigate several of these pitfalls by explicitly aligning eligibility criteria, treatment assignment, and follow-up start times.",
        "Grid stability studies increasingly focus on electromagnetic transient behavior as synchronous steam turbines retire. Inverter-based resources equipped with grid-forming controls can synthesize virtual voltage sources, yet current-limiting hardware ceilings still constrain fault-ride-through behavior compared with heavy rotating steel rotors.",
        "Meta-analytic synthesis combines effect sizes across heterogeneous study populations using random-effects models that explicitly partition within-study sampling variance from between-study tau-squared dispersion. Publication bias diagnostics such as funnel plots and trim-and-fill sensitivity analyses guard against overstated consensus estimates.",
        "Lifecycle thermodynamics of stationary storage systems must account for round-trip auxiliary loads, thermal management parasitics, calendar fade, and end-of-life recycling recovery rates rather than quoting cell-level nameplate efficiencies measured at laboratory room temperature.",
    ],
}

# Realistic transition sub-clauses mixed deterministically to create natural, non-repetitive
# multi-section long documents (4K & 16K) across diverse scenarios, dates, hardware configs, and cohorts.
SCENARIO_MODIFIERS = [
    ("In the Q3 production deployment across cluster West-04", "observing sustained 95th-percentile load"),
    ("During controlled ablation experiments on dual-die workstation nodes", "holding memory bandwidth constant"),
    ("Across three independent replication runs in the autumn audit", "comparing baseline and optimized configurations"),
    ("Within the secondary staging environment under synthetic burst replay", "monitoring thermal and allocator headroom"),
    ("Following the architectural review conducted in late November", "incorporating feedback from systems verification"),
    ("Under realistic multi-tenant traffic modeled from enterprise traces", "enforcing strict tail-latency SLOs"),
    ("In comparative cross-validation against reference float32 ground truth", "tracking worst-case numerical drift"),
    ("Throughout the seventy-two-hour endurance soak test", "verifying zero swap usage and flat active RAM"),
    ("When examining edge cases surfaced by adversarial fuzzing harnesses", "isolating concurrent state transitions"),
    ("From the perspective of long-term operational maintainability", "weighing implementation complexity against gains"),
    ("Evaluating sensitivity across batch widths from one to sixty-four", "measuring goodput per watt"),
    ("Re-analyzing the archival telemetry logs from last year's migration", "separating transient warmup artifacts"),
]

DOMAIN_DETAIL_SNIPPETS: dict[str, list[str]] = {
    "gpu_arch": [
        "Tiled 64x64 register blocking reduced shared-memory bank conflicts while keeping threadgroup allocation below 32 KiB per compute unit.",
        "Measured SLC read bandwidth reached 1.08 TB/s during steady decode, whereas unaligned tail rows dropped effective utilization by nearly 19 percent.",
        "Pinning hot Engram lookup entries inside a 16 GiB host LRU kept average NVMe page misses below 0.4 percent across 64K-context traces.",
        "Separating dense BF16 LM-head projections from MXFP8 trunk matmuls preserved top-1 agreement across all long-context reasoning probes.",
    ],
    "distributed_systems": [
        "Raising the Raft election timeout jitter range from 50 ms to 240 ms cut spurious split-vote episodes by an order of magnitude during SSD garbage-collection pauses.",
        "Checksumming WAL segments with CRC32C hardware instructions added less than 1.2 microseconds per 4 KiB frame while catching silent controller corruption immediately.",
        "Bounding per-tenant inflight write bytes prevented bulk backfill jobs from inflating interactive read latency past the 25 ms p99 SLO.",
        "Splitting metadata heartbeats onto a dedicated QoS traffic class kept quorum health stable even while 10 Gbps snapshot streams saturated the storage NIC.",
    ],
    "cpp_systems": [
        "Empirical perf traces on ARM64 confirmed that replacing `seq_cst` fences with paired `acquire`/`release` operations cut L2 invalidation traffic by 31 percent.",
        "Enforcing `noexcept` move constructors across ring payload types eliminated exception-table bloat and unlocked branchless memcpy fast paths.",
        "Sanitizer runs under ThreadSanitizer and AddressSanitizer validated zero data races across ten million randomized push-pop interleavings.",
        "Aligning ring descriptors to 128-byte boundaries matched Apple Silicon cache-line geometry and kept throughput linear up to sixteen worker threads.",
    ],
    "rust_systems": [
        "Miri verification over the intrusive linked-list waiter queue caught a subtle stacked-borrows violation when a future dropped immediately after wake.",
        "Switching from boxed trait objects to an enum-dispatched state machine eliminated two heap allocations per SSE chunk and shrank future sizes by 48 bytes.",
        "Instrumented latency histograms showed zero tail spikes once blocking file descriptors were quarantined onto a dedicated blocking threadpool.",
        "Packing slot generation counters alongside atomic state bits allowed lock-free validation of cancelled requests in a single 64-bit load.",
    ],
    "spectral_math": [
        "Computing the Fiedler vector on sparse 50,000-node expander instances confirmed the predicted O(log n) mixing scaling within a factor of 1.18.",
        "Perturbing even a small fraction of bridge edges altered the second eigenvalue sharply while leaving the bulk semicircle density virtually unchanged.",
        "Comparing Cheeger constants across regular and power-law graphs highlighted how low-degree dangling trees depress conductance without altering core expansion.",
        "Using Chebyshev polynomial filters to approximate heat-kernel diffusion avoided explicit matrix inversion while maintaining spectral accuracy.",
    ],
    "physics_statmech": [
        "Epsilon-expansion estimates to third order in d = 4 - eps closely matched conformal-bootstrap determinations of the 3D Ising anomalous dimension.",
        "Finite-size scaling collapse across lattice widths L = 32, 64, 128, and 256 verified that subleading correction-to-scaling exponents dominated only below L = 48.",
        "Swendsen-Wang cluster updates eliminated critical slowing down near T_c, lowering autocorrelation times from thousands of sweeps down to single digits.",
        "Evaluating specific-heat peaks across cooling rates distinguished true second-order divergence from kinetic glass-transition arrest.",
    ],
    "incident_dialogue": [
        "Metrics check confirmed `db_pool_wait_ms` climbed in exact lockstep with outbound TLS timeout spikes on the third-party compliance webhook.",
        "Enabling `idle_in_transaction_session_timeout = 15s` in staging immediately reproduced the clean abort path without cascading lock queues.",
        "Moving audit event emission to a transactional outbox table decoupled database commit latency completely from downstream HTTP availability.",
        "Adding exponential backoff with full jitter to `billing-worker-v3` cut retry amplification by 88 percent during synthetic fault injection.",
    ],
    "semiconductor_analysis": [
        "Channel checks across OSAT facilities indicate co-packaged optical and silicon-bridge tooling still faces 14-month equipment lead times.",
        "Thermal resistance modeling suggests micro-channel cold plates can extend single-socket TDP envelopes past 1,200 W with under 18 C junction-to-coolant delta.",
        "Sensitivity analysis shows every 2-percentage-point gain in HBM stack yield saves roughly 4.3 percent on finished accelerator bill-of-materials.",
        "Enterprise buyers evaluating on-premises inference appliances increasingly prioritize quiet acoustics and zero-swap memory residency over peak FLOP brochures.",
    ],
    "compiler_arch": [
        "Introducing a two-level shared-memory double-buffering pass hid 84 percent of global load latency on rectangular transformer projection matrices.",
        "Replacing greedy scalarization with cost-guided vector packing reduced spill instructions by 62 percent across the attention epilogue benchmark.",
        "Caching lowered MLIR modules keyed by canonicalized shape classes cut cold server startup JIT time from 9.4 seconds to 610 milliseconds.",
        "Formal translation validation via Alive2 caught a rare signed-overflow folding bug in an affine index simplification pattern before merge.",
    ],
    "llm_serving": [
        "Benchmarking 128K-context warm prefix hits showed that raising the resident hot-cache cap unlocked 350 ms TTFT even at half-million-token depths.",
        "Disabling speculative draft proposals only on slots with low acceptance entropy recovered 14 percent wasted verification compute under chaotic inputs.",
        "Adding per-slot KV ownership assertions eliminated cross-request bleed risks when physical pages recycled rapidly across jagged mixed-length waves.",
        "Tracking inter-token latency percentiles separately from TTFT exposed micro-stalls caused by synchronous host-side JSON serialization on large tool calls.",
    ],
    "python_systems": [
        "Switching the load generator from thread-per-client blocking sockets to a non-blocking asyncio state machine cut client RSS from 1.9 GiB to 38 MiB.",
        "Using `memoryview` slicing in the safetensors streaming writer avoided transient copies and sustained 4.2 GB/s throughput on local APFS SSDs.",
        "Explicitly flushing `SO_LINGER(1, 0)` on simulated abrupt disconnects reproduced kernel TCP RST semantics deterministically without relying on OS timeouts.",
        "Normalizing top-K log-probability dictionaries with residual tail folding kept KL comparisons numerically stable even when candidate tails shifted slightly.",
    ],
    "kv_engine_code": [
        "Audit counters on `KvBlockPool` confirmed `allocated_blocks == pinned_prefix_blocks` within 200 ms after 500 concurrent streaming sockets dropped mid-chunk.",
        "Pre-allocating jagged attention metadata buffers per decode tick eliminated malloc lock contention inside the GPU submission thread.",
        "Verifying SHA-256 digests of expanded MXFP8 row-scale tensors guaranteed zero quantization drift across offline weight-pack transformations.",
        "Separating read-only model weight pages from mutable KV workspaces simplified memory-pressure diagnostics via `/props` telemetry.",
    ],
    "convex_opt": [
        "Empirical convergence curves on 10,000-dimensional simplex regression confirmed the theoretical sqrt(log d) advantage of entropic mirror descent.",
        "Adaptive restart heuristics triggered whenever momentum aligned negatively with the current gradient damped Nesterov oscillations cleanly.",
        "Clipping stochastic gradients at a slowly growing quantile threshold restored high-probability convergence under synthetic Cauchy noise perturbations.",
        "Diagonal preconditioning combined with SVRG outer loops cut epoch count by 3.4x on ill-conditioned logistic loss benchmarks.",
    ],
    "info_theory": [
        "Monte Carlo verification across 1,000 synthetic categorical pairs confirmed that folding non-overlapping top-256 tail mass stays strictly non-negative.",
        "Comparing Miller-Madow bias-corrected entropy estimates against plug-in values highlighted noticeable downward bias whenever support size exceeded N/4.",
        "Asymmetric KL diagnostics immediately distinguished variance inflation (flattening) from logit over-sharpening when paired with signed bias tracking.",
        "Applying the data processing inequality to coarse-grained semantic clusters provided a sanity check against anomalous single-token outlier spikes.",
    ],
    "agent_dialogue": [
        "Isolating the failing test into a single deterministic replay fixture cut reproduction latency from twelve minutes of CI noise down to 1.8 seconds.",
        "Adding a structured trace log at the `</think>` to grammar-FSM transition revealed the exact token index where the forced tool prefix was skipped.",
        "Moving JSON schema compilation outside `queue_mu` dropped concurrency-32 p99 queueing delay from 412 ms to 58 ms in the follow-up benchmark.",
        "Verifying zero DSML marker leakage across both thinking-on and thinking-off streams closed the last remaining item on the tool-audit checklist.",
    ],
    "scientific_analysis": [
        "Hourly dispatch simulations across ten historical weather years demonstrated that pairing 4-hour batteries with 72-hour long-duration storage cut total system cost by 21 percent.",
        "Sensitivity analyses applying tipping-point imputation confirmed that primary clinical efficacy remained statistically significant under plausible dropout assumptions.",
        "Incorporating inverter current-ceiling models exposed local voltage sags during simulated three-phase faults that RMS-only grid tools missed.",
        "Cross-referencing capital depreciation curves with battery cycle-life warranties shifted optimal project sizing toward oversizing inverter headroom.",
    ],
}


def stable_seed(global_seed: int, *parts: object) -> int:
    h = hashlib.sha256()
    h.update(str(global_seed).encode("utf-8"))
    for p in parts:
        h.update(b"\x1f")
        h.update(str(p).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little")


def build_doc_body_paragraphs(spec: dict[str, Any], global_seed: int, target_tokens: int) -> list[str]:
    """Generate rich, realistic, non-repetitive paragraphs sufficient to exceed target_tokens."""
    rng = random.Random(stable_seed(global_seed, "body", spec["doc_id"], spec["slug"]))
    family = spec["topic_family"]
    base_paras = list(TOPIC_PARAGRAPHS[family])
    details = list(DOMAIN_DETAIL_SNIPPETS[family])
    # Also draw complementary cross-disciplinary context from neighboring families so 16K
    # documents have genuine breadth without looping identically.
    other_families = [k for k in TOPIC_PARAGRAPHS if k != family]

    # Estimate ~4.5 chars/token on dense technical prose; build generous margin (~6.0x)
    target_chars = int(target_tokens * 6.0)
    sections: list[str] = []
    sections.append(f"# {spec['title']}\n\n")
    total_chars = len(sections[0])

    sec_idx = 0
    while total_chars < target_chars:
        sec_idx += 1
        mod_a, mod_b = SCENARIO_MODIFIERS[(sec_idx * 5 + spec["doc_id"] * 3 + rng.randrange(len(SCENARIO_MODIFIERS))) % len(SCENARIO_MODIFIERS)]
        p1 = base_paras[(sec_idx + rng.randrange(len(base_paras))) % len(base_paras)]
        d1 = details[(sec_idx * 2 + rng.randrange(len(details))) % len(details)]
        d2 = details[(sec_idx * 2 + 1 + rng.randrange(len(details))) % len(details)]
        if d2 == d1:
            d2 = details[(details.index(d1) + 1) % len(details)]

        # Every 3rd section introduces a related cross-cutting observation from an adjacent topic
        cross = ""
        if sec_idx % 3 == 0:
            adj = other_families[(spec["doc_id"] + sec_idx) % len(other_families)]
            adj_snip = DOMAIN_DETAIL_SNIPPETS[adj][rng.randrange(len(DOMAIN_DETAIL_SNIPPETS[adj]))]
            cross = f" Cross-domain comparison reinforces this point: {adj_snip}"

        # Vary realistic quantitative anchors deterministically (never at the prediction tail!)
        cohort = 12 + (rng.randrange(88))
        delta_pct = round(3.2 + rng.random() * 24.5, 1)
        window_ms = 15 + rng.randrange(220)
        section_headings = [
            "Empirical Observations",
            "Design Trade-Offs",
            "Failure Mode Analysis",
            "Throughput & Latency Breakdown",
            "Verification Methodology",
            "Sensitivity & Boundary Conditions",
            "Architectural Implications",
            "Operational Lessons",
            "Scaling Behavior",
            "Comparative Synthesis",
        ]
        heading = section_headings[(sec_idx + spec["doc_id"]) % len(section_headings)]
        block = (
            f"## {sec_idx}. {heading}\n"
            f"{mod_a}, {mod_b} (sample n={cohort}, delta={delta_pct}%, window={window_ms} ms): "
            f"{p1}\n\n"
            f"{d1} {d2}{cross}\n\n"
        )
        sections.append(block)
        total_chars += len(block)

    return sections


def http_json(url: str, path: str, body: dict | None = None, timeout: int = 1800) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def tokenize_text(url: str, text: str, add_special: bool) -> list[int]:
    resp = http_json(url, "/tokenize", {"content": text, "add_special": add_special})
    toks = resp.get("tokens")
    if not isinstance(toks, list):
        raise RuntimeError(f"Unexpected /tokenize response: {list(resp.keys())}")
    return toks


def build_exact_probe_tokens(
    url: str,
    spec: dict[str, Any],
    pos_idx: int,
    tail_text: str,
    body_paragraphs: list[str],
    cache_mode: str,
    cached_body_tokens: list[int] | None,
) -> tuple[list[int], list[int]]:
    """Build exact-length prompt token IDs ending cleanly with the hand-authored natural tail.

    Returns (prompt_tokens, updated_cached_body_tokens).
    """
    target_ctx = int(spec["target_ctx"])
    tail_ids = tokenize_text(url, "\n## Final Assessment & Continuation\n" + tail_text, add_special=False)
    if len(tail_ids) >= target_ctx:
        raise RuntimeError(f"Tail length {len(tail_ids)} >= target_ctx {target_ctx}")

    if cache_mode == "shared":
        # All 8 positions in a doc share an identical prefix of fixed length so prefix cache hits cleanly.
        if cached_body_tokens is None:
            full_body = "".join(body_paragraphs)
            cached_body_tokens = tokenize_text(url, full_body, add_special=True)
        shared_prefix_len = target_ctx - 192
        ext_round = 0
        while len(cached_body_tokens) < shared_prefix_len:
            ext_round += 1
            extra = "".join(build_doc_body_paragraphs(spec, DEFAULT_SEED + ext_round * 997, max(2048, shared_prefix_len - len(cached_body_tokens))))
            cached_body_tokens.extend(tokenize_text(url, extra, add_special=False))
        prefix = cached_body_tokens[:shared_prefix_len]
        return prefix + tail_ids, cached_body_tokens

    # Cold mode: deterministic 1-line header at token 0 ensures cached_tokens == 0 on every probe,
    # exercising full wide prefill right up to the final logit token across all 128 positions!
    cold_header = f"[Hyperion KLD Probe | Doc {spec['doc_id']:02d} ({spec['slug']}) | Pos {pos_idx + 1}/8]\n"
    if cached_body_tokens is None:
        cached_body_tokens = tokenize_text(url, "".join(body_paragraphs), add_special=False)
    header_ids = tokenize_text(url, cold_header, add_special=True)
    need_body = target_ctx - len(header_ids) - len(tail_ids)
    if need_body < 0:
        raise RuntimeError(f"Header+tail exceeds target_ctx={target_ctx}")
    ext_round = 0
    while len(cached_body_tokens) < need_body + 800:
        ext_round += 1
        extra = "".join(build_doc_body_paragraphs(spec, DEFAULT_SEED + ext_round * 997, max(2048, need_body - len(cached_body_tokens) + 1024)))
        cached_body_tokens.extend(tokenize_text(url, extra, add_special=False))
    # Offset deterministically into body slightly per position so body context varies gently too,
    # while keeping exact target_ctx tokens.
    max_shift = max(0, len(cached_body_tokens) - need_body)
    shift = min(max_shift, pos_idx * 97) if max_shift > 0 else 0
    prompt_ids = header_ids + cached_body_tokens[shift : shift + need_body] + tail_ids
    assert len(prompt_ids) == target_ctx, f"Expected {target_ctx}, got {len(prompt_ids)}"
    return prompt_ids, cached_body_tokens


def compute_entropy_nats(top_logprobs: list[tuple[str, float]] | dict[str, float]) -> float:
    items = list(top_logprobs.items()) if isinstance(top_logprobs, dict) else list(top_logprobs)
    mass = 0.0
    h = 0.0
    for _, lp in items:
        p = math.exp(lp)
        if p > 0.0:
            mass += p
            h -= p * lp
    tail = max(1.0 - mass, 0.0)
    if tail > 1e-12:
        h -= tail * math.log(tail)
    return max(h, 0.0)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def get_swap_usage() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    except Exception as e:
        return f"unavailable: {e}"


def sha256_ints(ids: list[int]) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, ids)).encode("ascii"))
    return h.hexdigest()


def capture_suite(args: argparse.Namespace) -> None:
    models = http_json(args.url, "/v1/models")
    model_id = args.model or models["data"][0]["id"]
    selected_docs = select_docs(args)
    n_pos_per_doc = args.positions_per_doc
    total_probes = sum(min(n_pos_per_doc, len(d["tails"])) for d in selected_docs)

    print(
        f"=== Hyperion High-Entropy Natural KLD Capture ({SUITE_VERSION}) ===\n"
        f"  arm={args.arm}  model={model_id}  url={args.url}\n"
        f"  docs={len(selected_docs)}  positions/doc={n_pos_per_doc}  total_positions={total_probes}\n"
        f"  topk={args.topk}  cache_mode={args.cache_mode}  seed={args.seed}",
        flush=True,
    )

    swap_before = get_swap_usage()
    t_suite_start = time.perf_counter()
    probes: list[dict[str, Any]] = []
    entropies: list[float] = []

    for spec in selected_docs:
        body_paras = build_doc_body_paragraphs(spec, args.seed, int(spec["target_ctx"]))
        cached_body_toks: list[int] | None = None
        tails = spec["tails"][:n_pos_per_doc]

        for pos_idx, tail_text in enumerate(tails):
            prompt_ids, cached_body_toks = build_exact_probe_tokens(
                args.url,
                spec,
                pos_idx,
                tail_text,
                body_paras,
                args.cache_mode,
                cached_body_toks,
            )
            prompt_sha = sha256_ints(prompt_ids)
            t0 = time.perf_counter()
            resp = http_json(
                args.url,
                "/v1/completions",
                {
                    "model": model_id,
                    "prompt": prompt_ids,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": args.topk,
                    "stream": False,
                    "enable_mtp": False,
                    "enable_pld": False,
                    "enable_drafter": False,
                },
                timeout=args.timeout,
            )
            dt = time.perf_counter() - t0
            usage = resp.get("usage") or {}
            cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            pt = int(usage.get("prompt_tokens", len(prompt_ids)))
            choice = resp["choices"][0]
            lp = choice.get("logprobs")
            if not lp or not lp.get("top_logprobs"):
                raise RuntimeError(
                    f"Server returned missing logprobs for doc={spec['doc_id']} pos={pos_idx}: {choice}"
                )
            top_map: dict[str, float] = lp["top_logprobs"][0]
            # Sort descending by logprob so top-1 / top-5 rank ordering is explicit and deterministic
            ordered_top = sorted(top_map.items(), key=lambda kv: (-kv[1], kv[0]))
            top1_tok = lp["tokens"][0] if lp.get("tokens") else ordered_top[0][0]
            top1_lp = float(lp["token_logprobs"][0]) if lp.get("token_logprobs") else float(ordered_top[0][1])
            ent = compute_entropy_nats(ordered_top)
            entropies.append(ent)

            probe_rec = {
                "probe_id": f"d{spec['doc_id']:02d}_p{pos_idx:02d}",
                "doc_id": spec["doc_id"],
                "pos_id": pos_idx,
                "slug": spec["slug"],
                "domain": spec["domain"],
                "target_ctx": spec["target_ctx"],
                "prompt_tokens": pt,
                "prompt_sha256": prompt_sha,
                "cached_tokens": cached_toks,
                "ttft_ms": round(dt * 1000.0, 2),
                "prefill_tps": round(pt / max(dt, 1e-6), 1),
                "entropy_nats": round(ent, 6),
                "top1_token": top1_tok,
                "top1_lp": top1_lp,
                "n_top_logprobs": len(ordered_top),
                "top_logprobs": ordered_top,
            }
            probes.append(probe_rec)
            print(
                f"[{len(probes):3d}/{total_probes}] {probe_rec['probe_id']} ({spec['domain']:18s} {pt:5d}t "
                f"cached={cached_toks:5d}) pf={probe_rec['prefill_tps']:7.1f} t/s  "
                f"H={ent:.3f} nats  top1={top1_tok!r} (p={math.exp(top1_lp):.3f})",
                flush=True,
            )

    elapsed_s = time.perf_counter() - t_suite_start
    swap_after = get_swap_usage()
    suite_sha = hashlib.sha256(
        "\n".join(f"{p['probe_id']}:{p['prompt_sha256']}" for p in probes).encode("ascii")
    ).hexdigest()

    mean_ent = sum(entropies) / max(len(entropies), 1)
    med_ent = percentile(entropies, 50.0)
    min_ent = min(entropies) if entropies else 0.0
    report = {
        "suite_version": SUITE_VERSION,
        "suite_sha256": suite_sha,
        "arm": args.arm,
        "model_id": model_id,
        "seed": args.seed,
        "topk": args.topk,
        "cache_mode": args.cache_mode,
        "n_probes": len(probes),
        "elapsed_s": round(elapsed_s, 2),
        "swap_before": swap_before,
        "swap_after": swap_after,
        "entropy_summary": {
            "mean_entropy_nats": round(mean_ent, 6),
            "median_entropy_nats": round(med_ent, 6),
            "min_entropy_nats": round(min_ent, 6),
            "p10_entropy_nats": round(percentile(entropies, 10.0), 6),
            "p90_entropy_nats": round(percentile(entropies, 90.0), 6),
        },
        "probes": probes,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"\nCapture complete in {elapsed_s:.1f}s -> {out_path}\n"
        f"  suite_sha256={suite_sha[:16]}  n_probes={len(probes)}\n"
        f"  entropy: mean={mean_ent:.4f} nats  median={med_ent:.4f}  min={min_ent:.4f}\n"
        f"  swap_after: {swap_after}",
        flush=True,
    )


def pair_metrics(ref_probe: dict[str, Any], cand_probe: dict[str, Any]) -> dict[str, Any]:
    """Compute exact KL(P_ref || P_cand), entropy, top-1, top-5, abs logit diff, and signed bias."""
    ref_list: list[list[Any]] = ref_probe["top_logprobs"]
    cand_list: list[list[Any]] = cand_probe["top_logprobs"]

    ref_ordered = sorted(((t, float(v)) for t, v in ref_list), key=lambda kv: (-kv[1], kv[0]))
    cand_ordered = sorted(((t, float(v)) for t, v in cand_list), key=lambda kv: (-kv[1], kv[0]))
    rmap = dict(ref_ordered)
    cmap = dict(cand_ordered)

    s_r = 0.0
    s_c = 0.0
    kl = 0.0
    abs_diffs: list[float] = []
    signed_diffs: list[float] = []
    pw_abs_diff = 0.0

    for tok, vr in ref_ordered:
        vc = cmap.get(tok)
        if vc is not None:
            pr = math.exp(vr)
            pc = math.exp(vc)
            s_r += pr
            s_c += pc
            kl += pr * (vr - vc)
            diff = vc - vr  # cand - ref (positive = candidate assigns higher logprob)
            abs_diffs.append(abs(diff))
            signed_diffs.append(diff)
            pw_abs_diff += pr * abs(diff)

    tail_r = max(1.0 - s_r, 0.0)
    tail_c = max(1.0 - s_c, 1e-12)
    if tail_r > 1e-12:
        kl += tail_r * math.log(tail_r / tail_c)
    kl = max(kl, 0.0)

    h_ref = compute_entropy_nats(ref_ordered)
    h_cand = compute_entropy_nats(cand_ordered)

    ref_top1 = ref_probe.get("top1_token", ref_ordered[0][0])
    cand_top1 = cand_probe.get("top1_token", cand_ordered[0][0])
    top1_match = 1.0 if ref_top1 == cand_top1 else 0.0

    ref_top5 = {t for t, _ in ref_ordered[:5]}
    cand_top5 = {t for t, _ in cand_ordered[:5]}
    denom5 = max(1, min(5, len(ref_top5)))
    top5_overlap = len(ref_top5 & cand_top5) / float(denom5)

    # Top-1 logit/logprob diff on reference's top-1 token
    ref_top1_lp = rmap.get(ref_top1, ref_ordered[0][1])
    cand_on_ref_top1_lp = cmap.get(ref_top1, cand_ordered[-1][1] - 1.0)
    top1_signed_diff = cand_on_ref_top1_lp - ref_top1_lp

    mean_abs_diff = sum(abs_diffs) / max(len(abs_diffs), 1)
    mean_signed_diff = sum(signed_diffs) / max(len(signed_diffs), 1)

    return {
        "probe_id": ref_probe["probe_id"],
        "domain": ref_probe.get("domain", "unknown"),
        "target_ctx": ref_probe.get("target_ctx", 0),
        "kl": kl,
        "entropy_ref_nats": h_ref,
        "entropy_cand_nats": h_cand,
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "mean_abs_logit_diff": mean_abs_diff,
        "mean_signed_bias": mean_signed_diff,
        "prob_weighted_abs_lp_diff": pw_abs_diff,
        "top1_signed_bias": top1_signed_diff,
        "overlap_mass_ref": min(s_r, 1.0),
        "n_common_tokens": len(abs_diffs),
        "ref_top1": ref_top1,
        "cand_top1": cand_top1,
    }


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    kls = [r["kl"] for r in rows]
    h_refs = [r["entropy_ref_nats"] for r in rows]
    h_cands = [r["entropy_cand_nats"] for r in rows]
    return {
        "n": n,
        "mean_KL": sum(kls) / n,
        "median_KL": percentile(kls, 50.0),
        "p95_KL": percentile(kls, 95.0),
        "max_KL": max(kls),
        "mean_entropy_nats": sum(h_refs) / n,
        "cand_mean_entropy_nats": sum(h_cands) / n,
        "min_entropy_nats": min(h_refs),
        "top1_agree_pct": 100.0 * sum(r["top1_match"] for r in rows) / n,
        "top5_overlap_pct": 100.0 * sum(r["top5_overlap"] for r in rows) / n,
        "mean_abs_logit_diff": sum(r["mean_abs_logit_diff"] for r in rows) / n,
        "mean_signed_bias": sum(r["mean_signed_bias"] for r in rows) / n,
        "prob_weighted_abs_lp_diff": sum(r["prob_weighted_abs_lp_diff"] for r in rows) / n,
        "top1_signed_bias": sum(r["top1_signed_bias"] for r in rows) / n,
        "mean_overlap_mass_ref": sum(r["overlap_mass_ref"] for r in rows) / n,
    }


def compare_suite(args: argparse.Namespace) -> int:
    ref_path, cand_path = Path(args.compare[0]), Path(args.compare[1])
    ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
    cand_doc = json.loads(cand_path.read_text(encoding="utf-8"))

    ref_probes = ref_doc.get("probes")
    cand_probes = cand_doc.get("probes")
    if ref_probes is None or cand_probes is None:
        raise SystemExit("ERROR: Input JSON must contain 'probes' generated by kld_natural_128.py --capture")
    if len(ref_probes) != len(cand_probes):
        raise SystemExit(
            f"ERROR: Probe count mismatch: ref={len(ref_probes)} vs cand={len(cand_probes)}"
        )

    rows: list[dict[str, Any]] = []
    for rp, cp in zip(ref_probes, cand_probes):
        if rp["probe_id"] != cp["probe_id"]:
            raise SystemExit(f"ERROR: Probe ID mismatch: {rp['probe_id']} vs {cp['probe_id']}")
        if rp.get("prompt_sha256") != cp.get("prompt_sha256"):
            raise SystemExit(
                f"ERROR: Prompt token IDs differ on {rp['probe_id']}! "
                f"ref={rp.get('prompt_sha256')} vs cand={cp.get('prompt_sha256')}"
            )
        rows.append(pair_metrics(rp, cp))

    overall = summarize_subset(rows)

    by_ctx: dict[str, dict[str, Any]] = {}
    for ctx in sorted({r["target_ctx"] for r in rows}):
        by_ctx[str(ctx)] = summarize_subset([r for r in rows if r["target_ctx"] == ctx])

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({r["domain"] for r in rows}):
        by_domain[dom] = summarize_subset([r for r in rows if r["domain"] == dom])

    # Evaluate explicit PASS/FAIL gates
    failures: list[str] = []
    if overall["mean_KL"] > args.max_mean_kl:
        failures.append(f"mean_KL={overall['mean_KL']:.6f} > --max-mean-kl {args.max_mean_kl:.6f}")
    if args.max_p95_kl is not None and overall["p95_KL"] > args.max_p95_kl:
        failures.append(f"p95_KL={overall['p95_KL']:.6f} > --max-p95-kl {args.max_p95_kl:.6f}")
    if args.max_max_kl is not None and overall["max_KL"] > args.max_max_kl:
        failures.append(f"max_KL={overall['max_KL']:.6f} > --max-max-kl {args.max_max_kl:.6f}")
    if args.min_top1_agree is not None and overall["top1_agree_pct"] < args.min_top1_agree:
        failures.append(
            f"top1_agree={overall['top1_agree_pct']:.2f}% < --min-top1-agree {args.min_top1_agree:.2f}%"
        )
    if args.min_top5_overlap is not None and overall["top5_overlap_pct"] < args.min_top5_overlap:
        failures.append(
            f"top5_overlap={overall['top5_overlap_pct']:.2f}% < --min-top5-overlap {args.min_top5_overlap:.2f}%"
        )
    if overall["mean_entropy_nats"] < args.min_mean_entropy:
        failures.append(
            f"mean_entropy_nats={overall['mean_entropy_nats']:.4f} < --min-mean-entropy {args.min_mean_entropy:.4f} "
            f"(degenerate low-entropy probe warning!)"
        )

    passed = len(failures) == 0
    verdict = "PASS" if passed else "FAIL"

    top_outliers = sorted(rows, key=lambda r: -r["kl"])[:5]

    print("=" * 84)
    print(f"HYPERION 128-TOKEN NATURAL KLD PARITY GATE: {verdict}")
    print("=" * 84)
    print(f"  Reference : {ref_path} (arm={ref_doc.get('arm')}, model={ref_doc.get('model_id')})")
    print(f"  Candidate : {cand_path} (arm={cand_doc.get('arm')}, model={cand_doc.get('model_id')})")
    print(f"  Positions : {overall['n']}  (suite_sha256={str(ref_doc.get('suite_sha256', ''))[:16]})")
    print("-" * 84)
    print(
        f"  KL Divergence       : mean={overall['mean_KL']:.6f}  median={overall['median_KL']:.6f}  "
        f"p95={overall['p95_KL']:.6f}  max={overall['max_KL']:.6f}"
    )
    print(
        f"  Entropy (nats)      : ref_mean={overall['mean_entropy_nats']:.4f}  "
        f"cand_mean={overall['cand_mean_entropy_nats']:.4f}  ref_min={overall['min_entropy_nats']:.4f}"
    )
    print(
        f"  Rank Agreement      : top1_agree={overall['top1_agree_pct']:.2f}%  "
        f"top5_overlap={overall['top5_overlap_pct']:.2f}%"
    )
    print(
        f"  Logit Shift (lp)    : mean_abs_logit_diff={overall['mean_abs_logit_diff']:.6f}  "
        f"mean_signed_bias={overall['mean_signed_bias']:+.6f}"
    )
    print(
        f"  Prob-Wtd / Top-1    : pw_abs_lp_diff={overall['prob_weighted_abs_lp_diff']:.6f}  "
        f"top1_signed_bias={overall['top1_signed_bias']:+.6f}  "
        f"ref_mass_overlap={overall['mean_overlap_mass_ref']:.6f}"
    )
    print("-" * 84)
    print("  By Context Depth:")
    for ctx_k, s in by_ctx.items():
        print(
            f"    ctx={int(ctx_k):5d} (n={s['n']:3d}): mean_KL={s['mean_KL']:.6f}  p95_KL={s['p95_KL']:.6f}  "
            f"H={s['mean_entropy_nats']:.3f}  top1={s['top1_agree_pct']:.1f}%  top5={s['top5_overlap_pct']:.1f}%"
        )
    print("  By Domain:")
    for dom_k, s in by_domain.items():
        print(
            f"    {dom_k:18s} (n={s['n']:2d}): mean_KL={s['mean_KL']:.6f}  max_KL={s['max_KL']:.6f}  "
            f"H={s['mean_entropy_nats']:.3f}  top1={s['top1_agree_pct']:.1f}%"
        )
    print("  Top-5 KL Outliers:")
    for o in top_outliers:
        print(
            f"    {o['probe_id']} ({o['domain']:16s} ctx={o['target_ctx']:5d}): KL={o['kl']:.6f}  "
            f"H={o['entropy_ref_nats']:.3f}  ref={o['ref_top1']!r} vs cand={o['cand_top1']!r}"
        )
    print("-" * 84)
    if passed:
        print(f"  GATE RESULT: PASS (mean_KL={overall['mean_KL']:.6f} <= {args.max_mean_kl:.6f})")
    else:
        print("  GATE RESULT: FAIL")
        for fmsg in failures:
            print(f"    - {fmsg}")
    print("=" * 84)

    if args.compare_out:
        out = {
            "suite_version": SUITE_VERSION,
            "verdict": verdict,
            "passed": passed,
            "failures": failures,
            "thresholds": {
                "max_mean_kl": args.max_mean_kl,
                "max_p95_kl": args.max_p95_kl,
                "max_max_kl": args.max_max_kl,
                "min_top1_agree": args.min_top1_agree,
                "min_top5_overlap": args.min_top5_overlap,
                "min_mean_entropy": args.min_mean_entropy,
            },
            "ref_path": str(ref_path),
            "cand_path": str(cand_path),
            "ref_arm": ref_doc.get("arm"),
            "cand_arm": cand_doc.get("arm"),
            "overall": overall,
            "by_context": by_ctx,
            "by_domain": by_domain,
            "top_outliers": top_outliers,
            "per_probe": rows,
        }
        p = Path(args.compare_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved comparison JSON -> {p}")

    return 0 if passed else 1


def select_docs(args: argparse.Namespace) -> list[dict[str, Any]]:
    docs = list(DOC_SPECS)
    if args.contexts:
        wanted = {int(x.strip()) for x in args.contexts.split(",") if x.strip()}
        docs = [d for d in docs if int(d["target_ctx"]) in wanted]
    if args.max_docs is not None:
        docs = docs[: args.max_docs]
    if not docs:
        raise SystemExit("ERROR: No documents selected with given --contexts / --max-docs filter.")
    return docs


def run_dry_run(args: argparse.Namespace) -> int:
    docs = select_docs(args)
    n_pos = args.positions_per_doc
    total = 0
    domain_counts: dict[str, int] = {}
    ctx_counts: dict[int, int] = {}
    print(f"=== DRY-RUN: {SUITE_VERSION} (seed={args.seed}, cache_mode={args.cache_mode}) ===")
    for d in docs:
        body = "".join(build_doc_body_paragraphs(d, args.seed, int(d["target_ctx"])))
        tails = d["tails"][:n_pos]
        total += len(tails)
        domain_counts[d["domain"]] = domain_counts.get(d["domain"], 0) + len(tails)
        ctx_counts[int(d["target_ctx"])] = ctx_counts.get(int(d["target_ctx"]), 0) + len(tails)
        print(
            f"  doc={d['doc_id']:2d} ctx={d['target_ctx']:5d} domain={d['domain']:18s} "
            f"slug={d['slug']:28s} body_chars={len(body):6d} tails={len(tails)}"
        )
    print(f"Total continuation probes : {total}")
    print(f"By context                : {dict(sorted(ctx_counts.items()))}")
    print(f"By domain                 : {dict(sorted(domain_counts.items()))}")

    # Self-test compare math on synthetic non-degenerate distributions
    p_ref = [("memory", -1.20), ("bandwidth", -1.65), ("cache", -2.10), ("dispatch", -2.35), ("latency", -2.70), ("other", -3.20)]
    # Normalize synthetic probabilities to sum to 1
    z = math.log(sum(math.exp(v) for _, v in p_ref))
    p_ref = [(t, v - z) for t, v in p_ref]
    p_cand_same = list(p_ref)
    p_cand_pert = [(t, v + (0.04 if i % 2 == 0 else -0.04)) for i, (t, v) in enumerate(p_ref)]
    zp = math.log(sum(math.exp(v) for _, v in p_cand_pert))
    p_cand_pert = [(t, v - zp) for t, v in p_cand_pert]
    m0 = pair_metrics(
        {"probe_id": "self0", "domain": "test", "target_ctx": 4096, "top1_token": p_ref[0][0], "top_logprobs": p_ref},
        {"probe_id": "self0", "domain": "test", "target_ctx": 4096, "top1_token": p_cand_same[0][0], "top_logprobs": p_cand_same},
    )
    m1 = pair_metrics(
        {"probe_id": "self1", "domain": "test", "target_ctx": 4096, "top1_token": p_ref[0][0], "top_logprobs": p_ref},
        {"probe_id": "self1", "domain": "test", "target_ctx": 4096, "top1_token": p_cand_pert[0][0], "top_logprobs": p_cand_pert},
    )
    assert m0["kl"] < 1e-12 and m0["top1_match"] == 1.0 and m0["top5_overlap"] == 1.0, m0
    assert m1["kl"] > 0.0 and m1["entropy_ref_nats"] > 1.5, m1
    print(
        f"Math self-check PASS: identical_KL={m0['kl']:.2e}  perturbed_KL={m1['kl']:.6f}  "
        f"H={m1['entropy_ref_nats']:.4f} nats"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Project Hyperion M5 — Real High-Entropy 128-Token Paired KLD & Top-1/Top-5 Parity Gate",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true", help="Capture 128 next-token top-K distributions from server")
    mode.add_argument("--compare", nargs=2, metavar=("REF_JSON", "CAND_JSON"), help="Compare two capture JSON files and run PASS/FAIL gate")
    mode.add_argument("--dry-run", action="store_true", help="Verify suite structure, prompt counts, and KL math offline")

    # Capture options
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="mlx-serve base URL")
    ap.add_argument("--model", default=None, help="Explicit model id (default: first from /v1/models)")
    ap.add_argument("--arm", default="lossless", help="Label for this capture arm")
    ap.add_argument("--out", default=None, help="Output JSON path for --capture")
    ap.add_argument("--topk", type=int, default=256, help="Number of top logprobs to capture per position")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic corpus synthesis seed")
    ap.add_argument("--positions-per-doc", type=int, default=8, help="Natural continuation positions per doc (max 8 -> 128 total)")
    ap.add_argument("--contexts", default="4096,16384", help="Comma-separated target contexts to include")
    ap.add_argument("--max-docs", type=int, default=None, help="Optional cap on number of docs (smoke testing)")
    ap.add_argument(
        "--cache-mode",
        choices=("cold", "shared"),
        default="cold",
        help="'cold' runs full wide prefill per probe (cached=0); 'shared' shares doc prefix across 8 tails",
    )
    ap.add_argument("--timeout", type=int, default=1800, help="Per-request HTTP timeout in seconds")

    # Compare / Gate options
    ap.add_argument("--max-mean-kl", type=float, default=0.002, help="PASS/FAIL gate ceiling on mean_KL (exits 1 if exceeded)")
    ap.add_argument("--max-p95-kl", type=float, default=None, help="Optional gate ceiling on p95_KL")
    ap.add_argument("--max-max-kl", type=float, default=None, help="Optional gate ceiling on max_KL")
    ap.add_argument("--min-top1-agree", type=float, default=None, help="Optional gate floor on top1_agree (percent)")
    ap.add_argument("--min-top5-overlap", type=float, default=None, help="Optional gate floor on top5_overlap (percent)")
    ap.add_argument("--min-mean-entropy", type=float, default=0.5, help="Floor on mean reference entropy (nats) proving non-degeneracy")
    ap.add_argument("--compare-out", default=None, help="Optional path to save detailed comparison JSON")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.dry_run:
        return run_dry_run(args)
    if args.capture:
        if not args.out:
            ap.error("--capture requires --out <json>")
        capture_suite(args)
        return 0
    if args.compare:
        return compare_suite(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
