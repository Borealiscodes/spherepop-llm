# Technical Roadmap: Unified Sovereign Execution & Active Steering Substrate

**Status:** Active Engineering Plan  
**Target Stack:** `ndh-kin-bridge` • `ndh-mimeograph-engine` • `spherepop-llm` • `qwave`  
**Core Invariants:** Zero-Float Fixed-Point (`FP_OPS = 0`) • `0 B` Cloud Egress • `< 1.0 MB` Edge Core • Machine-Checked Proofs  

---

## 1. Objective

Transition the repository ecosystem from **verified structural baselines** (deterministic replay harnesses and post-hoc regex guards) into an **active, closed-loop runtime engine**. Every milestone below closes a specific gap where formal guarantees currently stop at single-token masks, static directives, or unproved truncation bounds.

---

## 2. Phase 1: Immediate Execution & Route Wiring (`v0.2.0-alpha`)

*Priority: Close existing Phase-2 gaps in the mimeograph and local inference pipeline.*

1. **HTTP Route Wiring & Read-Only Snapshot Enforcement**
   * **Target:** `ndh-mimeograph-engine` (`src/server.js`)
   * **Deliverables:**
     * Expose `POST /api/export` to compile offline, self-contained HTML zine bundles with embedded SHA-256 chain digests and zero external asset URLs.
     * Expose `POST /api/generate` passing read-only sheaf tension metrics and calibrated basis vectors into the local loopback inference client while locking `WitnessLedger` against write-back mutations.
2. **Phase-2 Deterministic CI Benchmarks**
   * **Target:** `ndh-mimeograph-engine` (`test/invariants.test.js`)
   * **Deliverables:**
     * **Export Containment Test:** Assert strict HTML escaping of untrusted payloads, presence of terminal chain digests, and zero external network references.
     * **Egress & Immutability Test:** Assert via mock transport that non-loopback hosts fail prior to dispatch, banned sequences are caught, and ledger head hashes remain bit-identical.

---

## 3. Phase 2: Active Sampler Control (`v0.2.0-beta`)

*Priority: Replace post-generation regex filtering with stateful, mid-generation logit masking.*

1. **Zero-Dependency Subword Prefix-Trie Masker**
   * **Target:** `ndh-kin-bridge` & `ndh-mimeograph-engine` (`src/logit_steerer.js`)
   * **Deliverables:**
     * Consume the binary GGUF vocabulary table extracted by the offline vocab parser to construct a compact BPE prefix trie in pure ES2022 JavaScript.
     * Track partial subword matches across autoregressive decoding steps and dynamically inject `-∞` masks into pre-softmax logits *before* forbidden multi-token phrases or fabricated attributions can complete.
2. **Constructive Event Grammar Integration**
   * **Target:** `spherepop-llm` (`kernel.py` / `program.py`) $\to$ `ndh-mimeograph-engine` (`src/checkpoint_rules.js`)
   * **Deliverables:**
     * Replace stateless single-turn directives with an append-only four-operator state machine (`Bind`, `Pop`, `Refuse`, `Collapse`).
     * Drive active logit mask profiles directly from verified event transitions and sheaf coboundary tension rather than static rule tables.
3. **Live Quantized Hardware-in-the-Loop Calibration**
   * **Target:** ARM64 / Termux & Local Loopback Backends
   * **Deliverables:**
     * Execute live calibration and prefix-collision sweeps against quantized 0.5B–8B local weights (`Qwen-2.5`, `Gemma-2`, `Llama-3`) to verify `0-ULP` basis reproducibility on constrained mobile silicon.

---

## 4. Phase 3: Formal Proofs & Native Systems Parity (`v0.3.0`)

*Priority: Extend mathematical proofs to fixed-point error bounds and achieve native binary parity.*

1. **Fixed-Point Truncation & Spectral Gap Theorems**
   * **Target:** `ndh-kin-bridge` (`lean4/LedgerBridgeMathlib.lean`)
   * **Deliverables:**
     * Prove that right-shift truncation in Q16.16 fixed-point multiplication stays bounded within $\le 1\text{ LSB}$ ($2^{-16}$) per tick.
     * Prove strict positive definiteness ($\lambda_1(L_{\mathcal{F}}) > 0$) for discrete sheaf Laplacians over twisted $SO(2)$ holonomy cycles.
2. **Native `#![no_std]` Rust Core Parity**
   * **Target:** `ndh-kin-bridge` (`crates/kin-core`)
   * **Deliverables:**
     * Port the fixed-point sheaf diffusion kernel, Lie commutator, and salience router to `#![no_std]` Rust (`FP_OPS = 0`).
     * Verify bit-exact 64-character SHA-256 receipt parity between Node/Browser ESM JavaScript and compiled Rust across $10,000$ continuous ticks.
3. **C-ABI Egress Gate & Offline Studio Packaging**
   * **Target:** `8b-is/qwave` container integration
   * **Deliverables:**
     * Route desktop workstation builds through the statically linked C-ABI egress allowlist (`qw_egress_permits`) while preserving the `< 1.0 MB` standalone ESM footprint for mobile/Termux deployments.

---

## 5. Phase 4: Hardware-in-the-Loop Accessibility & Physical I/O (`v0.4.0`)

*Priority: Validate real-time sensory parity on physical assistive hardware.*

1. **WebSerial & Refreshable Braille Hardware Bridge**
   * **Target:** `ndh-kin-bridge` (`src/ledger2_sensory.js`)
   * **Deliverables:**
     * Connect live ledger telemetry streams to WebSerial hardware pulses, `liblouis` refreshable Braille displays, and `NVDA`/`Orca` screen readers.
     * Enforce strict sensory clamping ($\le 850\text{ Hz}$ WebAudio low-pass ceiling and bounded frame luminance deltas) under peak commutator shock tests.

---

## 6. Hard Architectural Guardrails (Non-Negotiable Across All Phases)

* **One-Way Snapshot Boundary:** Stochastic LLM outputs and Ledger 2 sensory projections may never mutate Ledger 1 state or append unverified events to the cryptographic chain.
* **Zero External Network Egress:** All inference, embedding, and document rendering endpoints remain strictly locked to loopback interfaces (`127.0.0.1` / `[::1]`).
* **Explicit Scope Tagging:** Compressed latent layers or Mixture-of-Experts routing blocks outside the constructive verifier must remain tagged as unverified approximations.
