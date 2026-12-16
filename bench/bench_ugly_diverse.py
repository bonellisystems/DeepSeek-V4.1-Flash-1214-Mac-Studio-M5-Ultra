#!/opt/homebrew/bin/python3
"""Project Hyperion M5 — Diverse-Expert Ugly-Concurrency Benchmark (`c = 3, 17, 33, 60, 84, 120`).

Stress-tests `mlx-serve` + `DeepSeek-V4.1-Flash-1214` at ugly, non-power-of-two, non-bucket
concurrencies using **128 completely distinct domain prompts** (zero prompt repetition!):
  - 16 Systems / Low-Level Coding prompts (Rust, C++23, Zig, Go, ARM64 NEON, Metal, LLVM, WASM, etc.)
  - 16 Graduate Mathematics prompts (algebra, topology, probability, PDEs, spectral & number theory)
  - 16 Law & Jurisprudence prompts (maritime, UCC, GDPR, Delaware M&A, patent, antitrust, treaties)
  - 16 Chemistry & Materials prompts (organic, electrochemistry, catalysis, polymers, MOFs, NMR)
  - 16 History & Geopolitics prompts (economic history, institutions, maritime trade, monetary systems)
  - 16 Multilingual prompts in 16 distinct languages/scripts (ja, zh, ko, de, fr, es, ar, hi, ru, pt, it, tr, vi, pl, el, sv)
  - 16 JSON Tool Schema & Infrastructure Spec prompts (OpenAPI, K8s CRD, FHIR, SBOM, OTel, IAM, etc.)
  - 16 Systems Engineering & Hardware prompts (Apple Silicon NAX, CXL, NVMe ZNS, eBPF, RF, aerospace, grids)

Exercises ~256+ distinct routed experts every decode round and measures:
  - Aggregate `tok/s`, per-stream wall & decode `tok/s`
  - `p50 / p95 / p99` TTFT (s & ms) and ITL (ms/token)
  - `0` errors, `0` DSML markup leaks, `0` empty completions
  - Live macOS `vm_stat` wired RAM (`<= 380 GiB` XNU safety check), `sysctl vm.swapusage` (`0.00M` check),
    and `/props` active/KV memory telemetry
  - Supports `--thinking off` (`T=0.0`), `--thinking low` (`T=1.0`, `reasoning_effort="low"`), and `--thinking both`.

Usage:
  python3 bench/bench_ugly_diverse.py --url http://127.0.0.1:8080 --thinking both --out results/ugly_diverse.json
  python3 bench/bench_ugly_diverse.py --url http://127.0.0.1:8080 --concurrencies 3,17,33,60,84,120 --thinking off
  python3 bench/bench_ugly_diverse.py --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as dt
import json
import math
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "hyperion-ugly-diverse/1.0"
DEFAULT_CONCURRENCIES = "3,17,33,60,84,120"

DSML_LEAK_RE = re.compile(
    r"<｜DSML｜|<\|DSML\||</?function_calls>|</?invoke\b|tool_call_begin|<｜tool▁call",
    re.I,
)
SWAP_USED_RE = re.compile(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)", re.I)


# ---------------------------------------------------------------------------
# 128 Completely Distinct Prompts across 8 Domains (16 each, zero repeats!)
# ---------------------------------------------------------------------------

DIVERSE_PROMPTS: list[tuple[str, str]] = [
    # === 1. CODING (16) ===
    ("coding", "Write a concise Rust explanation and core struct layout for a lock-free skip list using crossbeam-style epoch reclamation, emphasizing how logical deletion marks prevent ABA corruption during unlink."),
    ("coding", "Explain how C++23 std::generator coroutines manage promise_type frame allocation and symmetric transfer, and show a minimal lazy Fibonacci generator that avoids recursive stack overflow."),
    ("coding", "Implement in Zig a comptime-generated SIMD lookup table for classifying ASCII CSV delimiters and quotes, explaining how @Vector masks speed up structural indexing."),
    ("coding", "Design a Go gRPC streaming snapshot installer for a Raft follower that throttles disk bandwidth, validates chunk SHA-256 digests, and atomically swaps the LSM directory on commit."),
    ("coding", "Describe the write-ahead log recovery algorithm for a copy-on-write B+Tree in Python, detailing checksum framing, torn-page detection, and idempotent redo ordering."),
    ("coding", "Write a Metal Shading Language threadgroup Blelloch exclusive prefix-sum kernel for 256-element tiles and explain how bank-conflict padding eliminates shared-memory stalls."),
    ("coding", "Show a TypeScript recursive-descent parser combinator library with typed error positions and memoized packrat caching for left-factored arithmetic expressions."),
    ("coding", "Explain how Haskell Software Transactional Memory implements optimistic concurrency control with TVar logs, retry blocking, and orElse composition for a double-entry ledger."),
    ("coding", "Write a PostgreSQL recursive CTE that detects all elementary directed cycles in a dependency graph table while bounding traversal depth and pruning visited paths."),
    ("coding", "Detail an ARM64 NEON vectorized UTF-8 validator using table lookups (vqtbl1q_u8) to catch overlong encodings, UTF-16 surrogates, and out-of-range code points in 16-byte chunks."),
    ("coding", "Explain warp-level butterfly reduction using CUDA __shfl_down_sync, contrasting register-only warp shuffles against shared-memory reductions for small block sizes."),
    ("coding", "Walk through how a dynamic linker resolves x86-64 R_X86_64_GLOB_DAT and R_X86_64_JUMP_SLOT ELF relocations during lazy PLT binding versus BIND_NOW hardening."),
    ("coding", "Describe the legality checks and profitability heuristics an LLVM loop-unswitching pass must evaluate before hoisting a loop-invariant branch outside a nested loop."),
    ("coding", "Design a segregated-fit WebAssembly linear memory allocator supporting memory.grow without invalidating existing offsets, minimizing internal fragmentation for 16B to 4KiB allocations."),
    ("coding", "Sketch an Erlang gen_statem circuit breaker with closed, open, and half-open states using state_timeout actions and sliding-window failure counters."),
    ("coding", "Explain how OCaml 5 algebraic effect handlers implement cooperative green-thread scheduling without monadic coloring, including one-shot continuation capture overhead."),

    # === 2. MATHEMATICS (16) ===
    ("math", "Prove using the Sylow theorems that no group of order 56 is simple, explicitly counting elements of order 7 and order 2."),
    ("math", "Outline the algebraic topology proof of Brouwer's fixed point theorem on the n-dimensional closed ball via the non-existence of a continuous retraction onto the boundary sphere."),
    ("math", "Construct a concrete sequence of measurable functions on [0,1] demonstrating why dropping the integrable dominating function hypothesis breaks Lebesgue's dominated convergence theorem."),
    ("math", "State the Perron-Frobenius theorem for irreducible aperiodic stochastic matrices and explain how the spectral gap controls geometric convergence to the unique stationary distribution."),
    ("math", "Explain Doob's optional stopping theorem for bounded stopping times and illustrate with a simple symmetric random walk why unbounded stopping times can violate E[M_tau] = E[M_0]."),
    ("math", "Summarize Galois's criterion for solvability of polynomials by radicals and explain why the alternating group A_5 being non-abelian simple blocks a general quintic formula."),
    ("math", "State the Riemann-Roch theorem for compact Riemann surfaces of genus g and compute the dimension of the space of meromorphic functions with at most a single pole of order 3 on an elliptic curve."),
    ("math", "Derive the cycloid solution to the brachistochrone problem from the Beltrami identity form of the Euler-Lagrange equation in calculus of variations."),
    ("math", "Explain the Radon-Nikodym theorem for sigma-finite measures, clarify absolute continuity mu << nu, and connect the Radon-Nikodym derivative to conditional expectation in probability."),
    ("math", "Derive the closed-form formula for the n-th Catalan number C_n using ordinary generating functions and the generalized binomial theorem."),
    ("math", "Explain the spectral theorem for compact self-adjoint operators on a separable Hilbert space and why non-compact bounded self-adjoint operators require projection-valued measures."),
    ("math", "Describe how the Kauffman bracket polynomial yields the Jones polynomial of an oriented link and why it distinguishes the right-handed trefoil from its mirror image."),
    ("math", "Derive the chord-and-tangent addition formulas for a short Weierstrass elliptic curve y^2 = x^3 + ax + b over a prime field F_p and explain the role of the point at infinity."),
    ("math", "Prove the multiplicative Chernoff upper tail bound for a sum of independent Bernoulli random variables using Markov's inequality on the moment generating function."),
    ("math", "Explain the role of the free group F_2 acting on S^2 and the Axiom of Choice in constructing a paradoxical decomposition in the Banach-Tarski theorem."),
    ("math", "State the Gagliardo-Nirenberg-Sobolev inequality in R^n for 1 <= p < n and explain how scaling invariance uniquely determines the critical Sobolev conjugate exponent p*."),

    # === 3. LAW & JURISPRUDENCE (16) ===
    ("law", "Compare the maritime law of salvage against the law of finds for historic shipwrecks in international waters, focusing on intent to abandon and equitable salvage awards."),
    ("law", "Analyze UCC Section 2-207 battle-of-the-forms between merchants when an acknowledgment contains an arbitration clause absent from the purchase order, distinguishing material alteration."),
    ("law", "Walk through the three-part legitimate interest assessment under GDPR Article 6(1)(f) for enterprise security telemetry logging, including purpose, necessity, and balancing tests."),
    ("law", "Explain when Delaware Revlon duties are triggered in a corporate change-of-control transaction and how enhanced scrutiny differs from the deferential business judgment rule."),
    ("law", "Break down the two-step Alice/Mayo framework under 35 U.S.C. Section 101 for evaluating patent eligibility of machine-learning inference acceleration claims."),
    ("law", "Explain the distinction between military necessity, distinction, and proportionality under Additional Protocol I of the Geneva Conventions when assessing dual-use infrastructure."),
    ("law", "Contrast classical consideration doctrine with Restatement (Second) of Contracts Section 90 promissory estoppel, identifying the four elements required to prevent injustice."),
    ("law", "Trace the shift in US antitrust law from Dr. Miles per se illegality to Leegin rule-of-reason analysis for minimum resale price maintenance agreements."),
    ("law", "Explain how commercial construction contracts allocate supply-chain disruption risk between force majeure clauses, price-escalation riders, and common-law impracticability."),
    ("law", "Analyze the commercial activity exception under the Foreign Sovereign Immunities Act (28 U.S.C. 1605(a)(2)), emphasizing nature-versus-purpose analysis from Weltover."),
    ("law", "Compare judicial review of federal agency statutory interpretations before and after Loper Bright Enterprises v. Raimondo, noting the continuing role of Skidmore persuasiveness."),
    ("law", "Evaluate the four statutory fair use factors under 17 U.S.C. Section 107 after Andy Warhol Foundation v. Goldsmith, focusing on commerciality and transformative purpose."),
    ("law", "Explain the common-law Rule Against Perpetuities, construct a classic fertile-octogenarian trap, and contrast it with modern statutory wait-and-see reforms."),
    ("law", "Distinguish testimonial from non-testimonial out-of-court statements under the Sixth Amendment Confrontation Clause following Crawford v. Washington and Davis v. Washington."),
    ("law", "Explain standing and arbitrary-and-capricious review when environmental plaintiffs challenge the adequacy of a federal agency's Environmental Impact Statement under NEPA."),
    ("law", "Summarize the narrow grounds for refusing recognition and enforcement of a foreign arbitral award under Article V of the 1958 New York Convention."),

    # === 4. CHEMISTRY & MATERIALS (16) ===
    ("chemistry", "Apply the Woodward-Hoffmann orbital symmetry rules to predict conrotatory versus disrotatory ring closure for thermal and photochemical 6-pi hexatriene electrocyclizations."),
    ("chemistry", "Explain Marcus theory of outer-sphere electron transfer, deriving the parabolic activation barrier and explaining why rates decrease in the Marcus inverted region."),
    ("chemistry", "Describe the chemical composition, formation mechanism, and passivating role of the solid-electrolyte interphase (SEI) on graphite anodes in carbonate lithium-ion cells."),
    ("chemistry", "Walk through the oxidative addition, transmetalation, and reductive elimination steps of a palladium-catalyzed Suzuki-Miyaura cross-coupling reaction, explaining the role of base."),
    ("chemistry", "Explain the electronic origin of static and dynamic Jahn-Teller tetragonal elongation in octahedral d9 Cu(II) coordination complexes using crystal field splitting."),
    ("chemistry", "Derive the qualitative phase diagram of a binary polymer blend from Flory-Huggins theory, distinguishing binodal coexistence curves from spinodal decomposition boundaries."),
    ("chemistry", "Analyze the rate-determining N2 dissociative chemisorption step over promoted iron catalysts in the Haber-Bosch process and explain the pressure-temperature thermodynamic trade-off."),
    ("chemistry", "Detail the structural chemistry of CRISPR-Cas9 target DNA recognition, PAM binding, R-loop unwinding, and dual HNH/RuvC magnesium-dependent phosphodiester cleavage."),
    ("chemistry", "Explain how ion migration and halide phase segregation degrade open-circuit voltage in mixed-halide lead perovskite solar cells and list two interfacial passivation strategies."),
    ("chemistry", "Explain why supercritical carbon dioxide near 31.1 C and 73.8 bar exhibits liquid-like solvation density with gas-like diffusivity for selective decaffeination and botanical extraction."),
    ("chemistry", "Account for kinetic endo selectivity in the Diels-Alder cycloaddition of cyclopentadiene with maleic anhydride using secondary orbital interactions and steric versus thermodynamic control."),
    ("chemistry", "Contrast competitive, non-competitive, and uncompetitive enzyme inhibition in Michaelis-Menten kinetics by showing how each alters apparent Vmax, Km, and Lineweaver-Burk slopes."),
    ("chemistry", "Explain reactant, transition-state, and product shape selectivity inside ZSM-5 aluminosilicate zeolite micropores during catalytic xylene isomerization."),
    ("chemistry", "Compare Type I Langmuir and Type IV capillary-condensation N2 adsorption isotherms in metal-organic frameworks (MOFs) and how BET surface area assumptions can fail."),
    ("chemistry", "Explain the Karplus equation relating vicinal 3J_HH NMR spin-spin coupling constants to dihedral torsion angles in rigid cyclohexane conformations."),
    ("chemistry", "Explain why 16-electron square-planar d8 Rh(I), Ir(I), and Pt(II) complexes systematically violate the 18-electron rule and why this enables facile oxidative addition."),

    # === 5. HISTORY & GEOPOLITICS (16) ===
    ("history", "Synthesize the systems-collapse hypothesis for the Late Bronze Age Collapse (~1200-1150 BCE), connecting Eastern Mediterranean tin-copper trade disruption, drought, and palatial fragility."),
    ("history", "Describe the urban planning, ward curfew system, and Silk Road cosmopolitan commerce of Tang Dynasty Chang'an during the reign of Emperor Xuanzong."),
    ("history", "Explain how the Venetian Arsenal pioneered standardized modular galley production in the 14th-16th centuries, including inventory staging and state-managed timber forestry."),
    ("history", "Evaluate the historiography surrounding the 1648 Peace of Westphalia: what aspects of territorial sovereignty were actually codified versus retroactively attributed by later theorists?"),
    ("history", "Analyze how the 1871-1873 Iwakura Mission shaped Meiji Japan's institutional borrowing across constitutional law, naval engineering, public education, and industrial banking."),
    ("history", "Explain the Triffin dilemma inherent in the 1944 Bretton Woods dollar-gold exchange standard and how persistent US balance-of-payments deficits led to the 1971 Nixon shock."),
    ("history", "Describe the scholarly manuscript economy, trans-Saharan gold-salt trade links, and Sankore jurist networks of 15th-16th century Timbuktu under the Mali and Songhai empires."),
    ("history", "Explain how the Hanseatic League enforced commercial contracts across Baltic and North Sea kontors without a centralized territorial army or unified sovereign."),
    ("history", "Analyze how the Inca Empire used knotted khipu cords, mit'a labor taxation, and qullqa roadside storehouses to administer a multi-ecological Andean economy without coinage."),
    ("history", "Examine the capital economics of early movable-type print shops in 15th-century Mainz and Nuremberg, particularly paper cost share, typefounding, and book-fair credit."),
    ("history", "Explain the fiscal and judicial logic of the Ottoman millet and timar systems from the 15th to 17th centuries and why tax-farming (iltizam) eventually weakened central extraction."),
    ("history", "Trace the global monetary consequences of Potosi and Zacatecas silver flows via the Manila Galleons into Ming China's Single Whip tax reform."),
    ("history", "Assess the role of turnpike trusts, private canal joint-stock financing, and country banks in lowering domestic transport costs during early British industrialization."),
    ("history", "Explain how Song Dynasty Sichuan merchants originated jiaozi promissory notes, why the imperial state monopolized issuance in 1024, and what triggered later over-issuance inflation."),
    ("history", "Analyze the institutional innovations of the Dutch East India Company (VOC) in 1602: permanent locked-in equity capital, secondary share trading in Amsterdam, and limited liability."),
    ("history", "Explain how the 1950 European Payments Union resolved bilateral currency inconvertibility under the Marshall Plan to restore multilateral intra-European trade."),

    # === 6. MULTILINGUAL (16 DISTINCT LANGUAGES / SCRIPTS) ===
    ("multilingual", "日本語で回答してください。分散データベースにおけるスナップショット分離（Snapshot Isolation）と直列化可能性（Serializability）の違い、およびWrite Skew異常が発生する具体例を簡潔に説明してください。"),
    ("multilingual", "请用中文简洁分析大规模稀疏混合专家模型（MoE）在推理阶段面临的显存带宽瓶颈，以及专家路由负载不均衡对批处理延迟的影响。"),
    ("multilingual", "한국어로 답변해 주세요. 현대 운영체제의 가상 메모리 시스템에서 페이지 폴트(Page Fault)가 처리되는 단계와 TLB 샷다운(TLB Shootdown)이 멀티코어 성능에 미치는 영향을 설명해 주세요."),
    ("multilingual", "Bitte antworte auf Deutsch: Erkläre den Unterschied zwischen deterministischer und probabilistischer Finalität in Blockchain-Konsensprotokollen und nenne die jeweiligen Vor- und Nachteile für Netzwerklatenz."),
    ("multilingual", "Répondez en français : Expliquez comment la transformée de Fourier rapide (FFT) réduit la complexité de la convolution discrète de O(n^2) à O(n log n) et donnez deux applications en traitement du signal."),
    ("multilingual", "Responde en español: Explica cómo funcionan las bombas de calor geotérmicas de ciclo cerrado, por qué su coeficiente de rendimiento (COP) supera el 300% y qué factores geológicos limitan su eficiencia."),
    ("multilingual", "أجب باللغة العربية بإيجاز: اشرح دور خوارزميات التشفير غير المتماثل مثل RSA ومنحنيات الإهليلج في تأمين مصافحة بروتوكول TLS 1.3 وتبادل المفاتيح."),
    ("multilingual", "कृपया हिंदी में संक्षेप में उत्तर दें: सौर ऊर्जा ग्रिड में इनवर्टर-आधारित संसाधनों के बढ़ने पर आवृत्ति स्थिरता (frequency stability) की चुनौतियाँ क्या हैं और बैटरी ऊर्जा भंडारण इसमें कैसे मदद करता है?"),
    ("multilingual", "Ответьте на русском языке: объясните принцип работы алгоритма консенсуса Paxos, роль акцепторов и пропозиторов, а также причину, по которой в практических системах часто применяют Multi-Paxos."),
    ("multilingual", "Responda em português: explique como a agricultura regenerativa e o plantio direto aumentam o sequestro de carbono orgânico no solo e reduzem a erosão hídrica em regiões tropicais."),
    ("multilingual", "Rispondi in italiano: descrivi il funzionamento dell'interferometria laser negli osservatori LIGO e Virgo e spiega come vengono filtrati i rumori sismici e termici per rilevare onde gravitazionali."),
    ("multilingual", "Türkçe olarak kısaca yanıtla: Modern SSD'lerde aşınma dengeleme (wear leveling), çöp toplama (garbage collection) ve TRIM komutunun yazma büyütme faktörü (write amplification) üzerindeki etkisini açıkla."),
    ("multilingual", "Hãy trả lời bằng tiếng Việt: Giải thích cách giao thức QUIC khắc phục hiện tượng tắc nghẽn đầu hàng (head-of-line blocking) của TCP và rút ngắn độ trễ thiết lập kết nối mạng di động."),
    ("multilingual", "Odpowiedz po polsku: wyjaśnij różnicę między indeksowaniem B-drzewem a strukturą LSM-tree w bazach danych oraz w jakich wzorcach obciążenia zapis/odczyt każda z nich ma przewagę."),
    ("multilingual", "Απάντησε στα ελληνικά συνοπτικά: Εξήγησε τη διαφορά μεταξύ εντροπίας Shannon και απόκλισης Kullback-Leibler στη θεωρία πληροφορίας και γιατί η KL δεν είναι συμμετρική μετρική."),
    ("multilingual", "Svara på svenska: Förklara hur fjärrvärmenät med spillvärmeåtervinning från datacenter fungerar tekniskt och vilka utmaningar som uppstår kring framledningstemperatur och säsongsvariationer."),

    # === 7. JSON TOOL SCHEMAS & STRUCTURED SPECS (16) ===
    ("json_tools", "Output a clean JSON Schema (Draft 2020-12) for an idempotent webhook delivery event carrying event_id, attempt_number, hmac_signature, payload object, and retry_policy enum."),
    ("json_tools", "Design a JSON representation of a Kubernetes CustomResourceDefinition status subresource tracking rolling GPU node pool upgrades, conditions array, observedGeneration, and cordoned nodes."),
    ("json_tools", "Write a compact JSON object modeling a GraphQL Federation subgraph service manifest for a billing service exposing Invoice and Subscription entities with key fields."),
    ("json_tools", "Emit a JSON IAM least-privilege policy document permitting an automated backup role to write encrypted objects to one S3 prefix while denying public ACLs and unencrypted uploads."),
    ("json_tools", "Provide an Apache Avro JSON schema for an e-commerce OrderSettled event supporting schema evolution with default values, logical timestamp-millis, and fixed decimal money."),
    ("json_tools", "Construct a concise valid HL7 FHIR R4 Observation JSON resource representing a systolic blood pressure reading of 118 mmHg with LOINC coding and effectiveDateTime."),
    ("json_tools", "Generate a structured JSON payload for a multi-currency payout API request including idempotency_key, source_ledger, destination_iban, fx_lock_quote, and compliance_metadata."),
    ("json_tools", "Express a Prometheus alerting rule set in JSON format defining multi-window burn-rate SLO alerts for API error budget exhaustion at 2% and 5% thresholds."),
    ("json_tools", "Produce a JSON diagnostic trace object illustrating the three messages of an OAuth 2.0 Authorization Code flow with PKCE (S256 code_challenge, code_verifier, and token response)."),
    ("json_tools", "Write a JSON OpenTelemetry span export example for an LLM inference request containing nested prefill, engram_lookup, and speculative_verify child spans with timing attributes."),
    ("json_tools", "Design a JSON DAG manifest for a CI/CD build matrix with build, unit_test, chaos_smoke, and canary_deploy stages specifying artifact dependencies and retry budgets."),
    ("json_tools", "Emit a JSON zero-downtime PostgreSQL schema migration plan for adding a non-null indexed column using expand-and-contract steps with lock_timeout guards."),
    ("json_tools", "Create a JSON feature-flag targeting ruleset supporting percentage rollouts hashed by tenant_id, allowlist overrides, environment constraints, and kill-switch fallback."),
    ("json_tools", "Author a JSON edge WAF rate-limiting policy combining token-bucket burst limits per ASN, sliding-window path rules for /v1/chat/completions, and challenge escalation actions."),
    ("json_tools", "Construct a minimal CycloneDX 1.5 Software Bill of Materials (SBOM) JSON document listing a compiled inference server binary, two native C++ libraries, and SHA-256 hashes."),
    ("json_tools", "Represent an automated incident response runbook as a JSON finite state machine with states DETECTED, TRIAGING, MITIGATING, VERIFYING, and RESOLVED plus transition guards."),

    # === 8. SYSTEMS ENGINEERING & HARDWARE (16) ===
    ("systems_hw", "Explain how Apple Silicon System Level Cache (SLC) mediates coherence between GPU shader cores, matrix coprocessors, and CPU performance clusters over unified LPDDR5X memory."),
    ("systems_hw", "Describe the CXL.cache and CXL.mem sub-protocols over PCIe Gen5, focusing on back-invalidation snoop filtering when an accelerator caches host DRAM lines."),
    ("systems_hw", "Analyze how NVMe Zoned Namespaces (ZNS) eliminate device-side garbage collection overhead by exposing append-only sequential write zones directly to host log-structured filesystems."),
    ("systems_hw", "Explain how Linux eBPF XDP_REDIRECT with AF_XDP zero-copy sockets bypasses sk_buff allocation to sustain line-rate 100 Gbps packet processing on commodity NICs."),
    ("systems_hw", "Break down DDR5 architectural changes versus DDR4—specifically dual 32-bit sub-channels per DIMM, same-bank refresh, and on-die ECC—and their effect on random-access latency."),
    ("systems_hw", "Compare ARM64 SVE2 vector-length-agnostic predication and gather-load instructions against fixed-width 128-bit NEON for sparse irregular matrix-vector products."),
    ("systems_hw", "Explain triple modular redundancy (TMR) with scrubbing in radiation-hardened spacecraft FPGAs and why single-event upsets in clock distribution still threaten voter integrity."),
    ("systems_hw", "Derive the cutoff frequency and group velocity dispersion relation for the TE10 dominant mode in a rectangular metallic microwave waveguide."),
    ("systems_hw", "Compare grid-following phase-locked-loop inverters with grid-forming virtual synchronous machine droop controls during an abrupt transmission line fault."),
    ("systems_hw", "Outline the thermodynamic cooling stages of a closed-cycle 3He/4He dilution refrigerator from the 4 K pulse tube down to the 10 mK mixing chamber."),
    ("systems_hw", "Explain how coherent optical DWDM receivers use dual-polarization QAM, digital chromatic dispersion compensation, and carrier phase recovery over 1,000 km fiber links."),
    ("systems_hw", "Explain the xenon-135 iodine-pit reactivity transient following a pressurized water reactor power reduction and why delayed neutron fractions govern control stability."),
    ("systems_hw", "Describe ARINC 653 time and space partitioning in IMA avionics RTOS architectures, explaining how fixed major/minor frame schedules prevent fault propagation across flight-critical partitions."),
    ("systems_hw", "Explain an extended Kalman filter fusing 10 Hz solid-state lidar odometry with 200 Hz IMU pre-integration, addressing timestamp skew and covariance inflation."),
    ("systems_hw", "Analyze why underwater acoustic OFDM communication suffers severe Doppler spread and sparse time-varying multipath compared with terrestrial RF OFDM."),
    ("systems_hw", "Explain the thermo-mechanical trade-offs of carbon-nanotube versus polysilicon EUV lithography pellicles under 600 W 13.5 nm source power, balancing transmission and sag."),
]

assert len(DIVERSE_PROMPTS) == 128, f"Expected 128 prompts, got {len(DIVERSE_PROMPTS)}"
assert len({p for _, p in DIVERSE_PROMPTS}) == 128, "Duplicate prompt detected in DIVERSE_PROMPTS!"


# ---------------------------------------------------------------------------
# System Telemetry Helpers (macOS vm_stat, swap, /props)
# ---------------------------------------------------------------------------

def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def read_macos_mem() -> dict[str, Any]:
    out: dict[str, Any] = {"swap_raw": "", "swap_used_mb": -1.0, "wired_gib": -1.0, "active_gib": -1.0, "compressor_gib": -1.0}
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        out["swap_raw"] = sw
        m = SWAP_USED_RE.search(sw)
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "M").upper()
            scale = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}.get(unit, 1.0)
            out["swap_used_mb"] = round(val * scale, 2)
    except Exception as e:
        out["swap_raw"] = f"err: {e}"

    try:
        vm = subprocess.check_output(["vm_stat"], text=True)
        page_sz = 16384
        pm = re.search(r"page size of (\d+) bytes", vm)
        if pm:
            page_sz = int(pm.group(1))
        for line in vm.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            v_num = re.sub(r"[^0-9]", "", v)
            if not v_num:
                continue
            gib = (int(v_num) * page_sz) / float(1024 ** 3)
            kl = k.strip().lower()
            if kl == "pages wired down":
                out["wired_gib"] = round(gib, 2)
            elif kl == "pages active":
                out["active_gib"] = round(gib, 2)
            elif kl == "pages occupied by compressor":
                out["compressor_gib"] = round(gib, 2)
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Pure-Stdlib Async HTTP/1.1 + Chunked SSE Client
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class StreamResult:
    idx: int
    domain: str
    ok: bool
    http_status: int
    error: str | None = None
    ttft_s: float = 0.0
    wall_s: float = 0.0
    dec_s: float = 0.0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    itl_ms_list: list[float] = dataclasses.field(default_factory=list)
    finish_reason: str | None = None
    dsml_leak: bool = False
    empty: bool = False


async def _read_chunked(reader: asyncio.StreamReader, timeout: float, on_data: Any) -> None:
    while True:
        sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not sz_line:
            return
        tok = sz_line.split(b";", 1)[0].strip()
        if not tok:
            continue
        n = int(tok, 16)
        if n == 0:
            while True:
                trl = await asyncio.wait_for(reader.readline(), timeout=timeout)
                if not trl or trl in (b"\r\n", b"\n"):
                    break
            return
        data = await asyncio.wait_for(reader.readexactly(n), timeout=timeout)
        await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
        on_data(data)


async def http_get_json(host: str, port: int, path: str, timeout: float = 20.0) -> dict[str, Any]:
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, limit=8 * 1024 * 1024), timeout=timeout)
    try:
        req = f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
        writer.write(req)
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        parts = status_line.decode("latin-1").strip().split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        hdrs: dict[str, str] = {}
        while True:
            hl = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not hl or hl in (b"\r\n", b"\n"):
                break
            if b":" in hl:
                k, v = hl.decode("latin-1").split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
        buf = bytearray()
        if "chunked" in hdrs.get("transfer-encoding", "").lower():
            await _read_chunked(reader, timeout, buf.extend)
        elif "content-length" in hdrs and hdrs["content-length"].isdigit():
            buf.extend(await asyncio.wait_for(reader.readexactly(int(hdrs["content-length"])), timeout=timeout))
        else:
            while True:
                c = await asyncio.wait_for(reader.read(65536), timeout=timeout)
                if not c:
                    break
                buf.extend(c)
        if status != 200:
            raise RuntimeError(f"GET {path} -> HTTP {status}: {buf[:200]!r}")
        return json.loads(buf.decode("utf-8", errors="replace"))
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def stream_one_chat(
    host: str,
    port: int,
    model_id: str,
    idx: int,
    domain: str,
    prompt: str,
    thinking_mode: str,
    max_tokens: int,
    timeout: float,
) -> StreamResult:
    body_obj: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking_mode == "off":
        body_obj["temperature"] = 0.0
        body_obj["chat_template_kwargs"] = {"thinking": False}
        body_obj["enable_thinking"] = False
    else:
        body_obj["temperature"] = 1.0
        body_obj["top_p"] = 1.0
        body_obj["reasoning_effort"] = "low"
        body_obj["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": "low"}
        body_obj["enable_thinking"] = True

    body = json.dumps(body_obj).encode("utf-8")
    t0 = time.perf_counter()
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, limit=8 * 1024 * 1024), timeout=30.0)
        hdr = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr)
        writer.write(body)
        await asyncio.wait_for(writer.drain(), timeout=30.0)

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            return StreamResult(idx=idx, domain=domain, ok=False, http_status=0, error="EOF before status", wall_s=time.perf_counter() - t0)
        parts = status_line.decode("latin-1", errors="replace").strip().split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        hdrs: dict[str, str] = {}
        while True:
            hl = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not hl or hl in (b"\r\n", b"\n"):
                break
            if b":" in hl:
                k, v = hl.decode("latin-1", errors="replace").split(":", 1)
                hdrs[k.strip().lower()] = v.strip()

        if status != 200:
            err_buf = await asyncio.wait_for(reader.read(4096), timeout=15.0)
            return StreamResult(
                idx=idx,
                domain=domain,
                ok=False,
                http_status=status,
                error=f"HTTP {status}: {err_buf[:180]!r}",
                wall_s=time.perf_counter() - t0,
            )

        line_buf = bytearray()
        first_tok_t: float | None = None
        last_tok_t: float | None = None
        itl_ms: list[float] = []
        content_parts: list[str] = []
        reason_parts: list[str] = []
        finish_reason: str | None = None
        comp_toks = 0
        prompt_toks = 0
        chunk_toks = 0

        def on_bytes(chunk: bytes) -> None:
            nonlocal first_tok_t, last_tok_t, finish_reason, comp_toks, prompt_toks, chunk_toks
            line_buf.extend(chunk)
            while True:
                nl = line_buf.find(b"\n")
                if nl < 0:
                    break
                raw = bytes(line_buf[:nl]).rstrip(b"\r")
                del line_buf[: nl + 1]
                if not raw or raw.startswith(b":") or not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip().decode("utf-8", errors="replace")
                if payload == "[DONE]":
                    continue
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if obj.get("usage"):
                    u = obj["usage"]
                    if u.get("completion_tokens"):
                        comp_toks = int(u["completion_tokens"])
                    if u.get("prompt_tokens"):
                        prompt_toks = int(u["prompt_tokens"])
                choices = obj.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt:
                    content_parts.append(str(txt))
                if rsn:
                    reason_parts.append(str(rsn))
                if txt or rsn:
                    now = time.perf_counter()
                    chunk_toks += 1
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        itl_ms.append((now - last_tok_t) * 1000.0)
                    last_tok_t = now

        if "chunked" in hdrs.get("transfer-encoding", "").lower():
            await _read_chunked(reader, timeout, on_bytes)
        else:
            while True:
                c = await asyncio.wait_for(reader.read(8192), timeout=timeout)
                if not c:
                    break
                on_bytes(c)

        t_end = time.perf_counter()
        wall_s = t_end - t0
        ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
        dec_s = max(t_end - first_tok_t, 1e-6) if first_tok_t is not None else wall_s
        full_content = "".join(content_parts)
        full_reason = "".join(reason_parts)
        eff_comp = comp_toks if comp_toks > 0 else chunk_toks
        leaked = bool(DSML_LEAK_RE.search(full_content) or DSML_LEAK_RE.search(full_reason))
        is_empty = (len(full_content.strip()) == 0 and len(full_reason.strip()) == 0)

        return StreamResult(
            idx=idx,
            domain=domain,
            ok=(not leaked and not is_empty),
            http_status=200,
            error=("DSML_LEAK" if leaked else "EMPTY_OUTPUT" if is_empty else None),
            ttft_s=ttft_s,
            wall_s=wall_s,
            dec_s=dec_s,
            completion_tokens=eff_comp,
            prompt_tokens=prompt_toks,
            itl_ms_list=itl_ms,
            finish_reason=finish_reason,
            dsml_leak=leaked,
            empty=is_empty,
        )
    except Exception as e:
        return StreamResult(
            idx=idx,
            domain=domain,
            ok=False,
            http_status=0,
            error=f"{type(e).__name__}: {e}",
            wall_s=time.perf_counter() - t0,
        )
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def run_mode(
    host: str,
    port: int,
    model_id: str,
    concurrencies: list[int],
    thinking_mode: str,
    max_tokens: int,
    timeout: float,
    max_wired_gib: float,
    prompt_offset: int,
) -> dict[str, Any]:
    print(f"\n=== Ugly-Concurrency Diverse-Expert Sweep (thinking={thinking_mode}, T={'0.0' if thinking_mode == 'off' else '1.0'}, max_tokens={max_tokens}) ===", flush=True)
    rows: list[dict[str, Any]] = []
    any_fail = False

    for c in concurrencies:
        if c > len(DIVERSE_PROMPTS):
            raise SystemExit(f"Concurrency {c} exceeds 128 distinct prompts!")
        # Pick `c` completely distinct prompts rotated cleanly across all 8 domains (stride across domains!)
        selected: list[tuple[str, str]] = []
        for i in range(c):
            # Interleave all 8 domains round-robin so even c=3 or c=17 hits maximum expert diversity!
            dom_idx = (i + prompt_offset) % 8
            within_dom = ((i + prompt_offset) // 8) % 16
            p_idx = dom_idx * 16 + within_dom
            selected.append(DIVERSE_PROMPTS[p_idx])
        assert len({p for _, p in selected}) == c, "Non-unique prompts in wave!"

        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(
                stream_one_chat(host, port, model_id, i, dom, prompt, thinking_mode, max_tokens, timeout)
            )
            for i, (dom, prompt) in enumerate(selected)
        ]
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0

        mem = read_macos_mem()
        props_mem: dict[str, Any] = {}
        try:
            props = await http_get_json(host, port, "/props", timeout=15.0)
            props_mem = props.get("memory") or {}
        except Exception:
            pass

        ok_res = [r for r in results if r.ok]
        errs = len(results) - len(ok_res)
        leaks = sum(1 for r in results if r.dsml_leak)
        empties = sum(1 for r in results if r.empty)
        tot_toks = sum(r.completion_tokens for r in ok_res)
        agg_tps = tot_toks / max(wall_s, 1e-6)
        per_wall = agg_tps / max(c, 1)
        per_dec_list = [r.completion_tokens / max(r.dec_s, 1e-6) for r in ok_res if r.completion_tokens > 0]
        per_dec = sum(per_dec_list) / max(len(per_dec_list), 1)

        ttfts_s = [r.ttft_s for r in ok_res]
        all_itls = [x for r in ok_res for x in r.itl_ms_list]

        p50_ttft = percentile(ttfts_s, 50.0)
        p95_ttft = percentile(ttfts_s, 95.0)
        p99_ttft = percentile(ttfts_s, 99.0)
        p50_itl = percentile(all_itls, 50.0)
        p95_itl = percentile(all_itls, 95.0)
        p99_itl = percentile(all_itls, 99.0)

        wired_ok = mem["wired_gib"] < 0 or mem["wired_gib"] <= max_wired_gib
        swap_ok = mem["swap_used_mb"] <= 0.0
        slo_pass = (errs == 0 and leaks == 0 and p95_ttft < 2.0 and per_wall >= 15.0 and wired_ok and swap_ok)
        if errs > 0 or leaks > 0 or not wired_ok or not swap_ok:
            any_fail = True

        row = {
            "concurrency": c,
            "unique_prompts": len({p for _, p in selected}),
            "domains_hit": len({d for d, _ in selected}),
            "ok": len(ok_res),
            "errors": errs,
            "dsml_leaks": leaks,
            "empty": empties,
            "total_tokens": tot_toks,
            "wall_s": round(wall_s, 3),
            "agg_tok_s": round(agg_tps, 1),
            "per_stream_wall_tok_s": round(per_wall, 2),
            "per_stream_dec_tok_s": round(per_dec, 2),
            "p50_ttft_s": round(p50_ttft, 3),
            "p95_ttft_s": round(p95_ttft, 3),
            "p99_ttft_s": round(p99_ttft, 3),
            "p50_itl_ms": round(p50_itl, 2),
            "p95_itl_ms": round(p95_itl, 2),
            "p99_itl_ms": round(p99_itl, 2),
            "wired_gib": mem["wired_gib"],
            "swap_used_mb": mem["swap_used_mb"],
            "props_active_gib": round(int(props_mem.get("active_bytes", 0)) / float(1024 ** 3), 2),
            "props_kv_mib": round(int(props_mem.get("kv_cache_bytes", 0)) / float(1024 ** 2), 1),
            "slo_pass": slo_pass,
        }
        rows.append(row)
        print(
            f"  c={c:3d} ({row['domains_hit']} doms) ok={row['ok']:3d}/{c:<3d} err={errs} leak={leaks} | "
            f"agg={agg_tps:7.1f} t/s  stream={per_wall:5.1f} (dec {per_dec:5.1f}) | "
            f"TTFT p50/p95/p99={p50_ttft:.2f}/{p95_ttft:.2f}/{p99_ttft:.2f}s  "
            f"ITL p50/p95/p99={p50_itl:.1f}/{p95_itl:.1f}/{p99_itl:.1f}ms | "
            f"wired={mem['wired_gib']:.1f}G swap={mem['swap_used_mb']:.2f}M  "
            f"{'SLO-PASS' if slo_pass else 'SLO-MISS'}",
            flush=True,
        )

    slo_rows = [r for r in rows if r["slo_pass"]]
    best_slo = max(slo_rows, key=lambda r: r["agg_tok_s"]) if slo_rows else None
    peak_row = max(rows, key=lambda r: r["agg_tok_s"]) if rows else None
    return {
        "thinking": thinking_mode,
        "temperature": 0.0 if thinking_mode == "off" else 1.0,
        "max_tokens": max_tokens,
        "hard_fail": any_fail,
        "max_slo_concurrency": best_slo["concurrency"] if best_slo else 0,
        "max_slo_agg_tok_s": best_slo["agg_tok_s"] if best_slo else 0.0,
        "peak_agg_concurrency": peak_row["concurrency"] if peak_row else 0,
        "peak_agg_tok_s": peak_row["agg_tok_s"] if peak_row else 0.0,
        "rows": rows,
    }


async def run_async(args: argparse.Namespace) -> int:
    parsed = urllib.parse.urlparse(args.url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    models = await http_get_json(host, port, "/v1/models")
    model_id = args.model or models["data"][0]["id"]
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    modes = ["off", "low"] if args.thinking == "both" else [args.thinking]

    print(f"Hyperion Ugly-Concurrency Diverse-Expert Bench ({SCHEMA_VERSION})")
    print(f"  url={args.url}  model={model_id}  concurrencies={concurrencies}  modes={modes}")

    mode_results: dict[str, Any] = {}
    hard_fail = False
    for m_idx, mode in enumerate(modes):
        res = await run_mode(
            host,
            port,
            model_id,
            concurrencies,
            mode,
            args.max_tokens,
            args.timeout,
            args.max_wired_gib,
            prompt_offset=m_idx * 3,
        )
        mode_results[mode] = res
        if res["hard_fail"]:
            hard_fail = True

    report = {
        "schema": SCHEMA_VERSION,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "url": args.url,
        "model": model_id,
        "concurrencies": concurrencies,
        "max_wired_gib_limit": args.max_wired_gib,
        "results": mode_results,
        "verdict": "FAIL" if hard_fail else "PASS",
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report -> {p}")
    return 1 if hard_fail else 0


def run_dry_run(args: argparse.Namespace) -> int:
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    dom_counts: dict[str, int] = {}
    for dom, _ in DIVERSE_PROMPTS:
        dom_counts[dom] = dom_counts.get(dom, 0) + 1
    assert len(DIVERSE_PROMPTS) == 128
    assert len({p for _, p in DIVERSE_PROMPTS}) == 128
    mem = read_macos_mem()
    print(f"=== DRY-RUN: {SCHEMA_VERSION} ===")
    print(f"  Total unique prompts : {len(DIVERSE_PROMPTS)} (100% unique, 0 repeats)")
    print(f"  Domains (8 x 16)     : {dom_counts}")
    print(f"  Ugly concurrencies   : {concurrencies}  thinking={args.thinking}")
    print(f"  Host telemetry check : wired={mem['wired_gib']} GiB  swap={mem['swap_used_mb']} MiB")
    print("  DRY-RUN PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Project Hyperion M5 — Diverse-Expert Ugly-Concurrency Benchmark (128 Unique Prompts)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="mlx-serve base URL")
    ap.add_argument("--model", default=None, help="Model ID (default: first from /v1/models)")
    ap.add_argument("--concurrencies", default=DEFAULT_CONCURRENCIES, help="Comma-separated ugly concurrencies (max 128)")
    ap.add_argument("--thinking", choices=("off", "low", "both"), default="both", help="Thinking mode: off (T=0.0), low (T=1.0), or both")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per stream")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-stream read timeout in seconds")
    ap.add_argument("--max-wired-gib", type=float, default=380.0, help="XNU safety ceiling on macOS wired RAM (GiB)")
    ap.add_argument("--out", default=None, help="Output JSON report path")
    ap.add_argument("--dry-run", action="store_true", help="Verify 128 unique prompts and telemetry offline")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.dry_run:
        return run_dry_run(args)
    return asyncio.run(run_async(args))


if __name__ == "__main__":
    sys.exit(main())
