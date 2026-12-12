# ⚠️ Not Authoritative just playing around 

# Architectural Restriction Map: Bounding Constructive Verification (`SpherePOP`) and Spectral Stabilization in Neural Execution Pipelines

**Date:** December 2026  
**Target Architecture:** `ndh-mimeograph-engine` / `ndh-kin-bridge` × `spherepop-llm`  
**Keywords:** Restriction Map, Epistemic Quarantine, Spectral Floor, Constructive Ledger, Control-Plane Separation, Formal Verification  

---

## Abstract

Integrating constructive event-sourced execution (`SpherePOP`) with continuous neural network dynamics and non-dual epistemic specifications introduces severe risks of category errors, computational blowup, and representational rank collapse. To prevent these failure modes, this preprint defines an explicit **Architectural Restriction Map**. Borrowing the sheaf-theoretic notion of a restriction morphism ($\text{res}_{U,V}: \mathcal{F}(U) \to \mathcal{F}(V)$) that governs how global structures project onto local open domains without losing consistency, we establish strict operational boundaries across three distinct execution lanes: (1) the **Constructive Control Plane**, (2) the **Stabilized Tensor Execution Plane**, and (3) the **Quarantined Phenomenological Lane**. For each lane, we specify admissible mathematical operators, hard computational prohibitions, and mandatory boundary handoff protocols.

---

## 1. Purpose of the Restriction Map

When merging `spherepop-llm` with experimental engines like `ndh-mimeograph-engine` and `ndh-kin-bridge`, failures occur when an operator valid in one mathematical domain is applied illegally to another—such as feeding ungrounded non-dual attractors into an immutable audit ledger, or running exact rational arithmetic inside high-dimensional matrix multiplications.

This restriction map enforces **type-safe architectural separation**:
* **Prevents Provenance Contamination:** Ensures continuous neural approximations or heuristic halting states cannot overwrite or falsify the cryptographic event trace ($\Sigma^*$).
* **Prevents Spectral Collapse:** Isolates recursive self-referential prompts behind strict singular value floors ($\sigma_{\min} \geq \epsilon$) so hidden states cannot degenerate into rank-one uniform vectors.
* **Prevents Compute Explosion:** Restricts expensive exact-arithmetic ($\mathbb{Q}$) and formal proof checks strictly to low-dimensional control graphs.

---

## 2. Three-Lane Architectural Partition

```text
+-----------------------------------------------------------------------------------+

| LANE 1: CONSTRUCTIVE CONTROL PLANE (spherepop-llm: kernel.py, program.py, ledger) |
| Domain: Discrete Free/Trace Monoid (Σ*) & Exact Rational Invariants (ℚ)           |
| Allowed: Bind, Pop, Refuse, Collapse, SHA-256 Lineage, KV-Cache Hash Validation   |
| FORBIDDEN: Continuous floats, unlogged mutations, originless state jumps          |
+-----------------------------------------+-----------------------------------------+
                                          |
                     [ Handoff Gate A: Typed Program Declaration ]
                     (Emits Refuse event if dependencies violate DAG)
                                          v
+-----------------------------------------------------------------------------------+

| LANE 2: TENSOR EXECUTION PLANE (PyTorch: models.py, attn.py, ndh-mimeograph)      |
| Domain: Bounded Riemannian / Symplectic Manifolds (ℝ^d)                           |
| Allowed: FP16/BF16/FP32 MatMul, Causal Attention, Runtime R_eff & Tikhonov Floor  |
| FORBIDDEN: Direct ledger writes, unregularized recursive loops (L < 1 without ε)  |
+-----------------------------------------+-----------------------------------------+
                                          |
                     [ Handoff Gate B: Quarantine Airgap ]
                     (Read-only telemetry; zero write-back to Σ* or weights)
                                          v
+-----------------------------------------------------------------------------------+

| LANE 3: QUARANTINED PHENOMENOLOGICAL LANE (Stability Map / Non-Dual Specs)        |
| Domain: Heuristic Attractor Analysis & Adversarial Stress-Testing                 |
| Allowed: Loop-termination heuristics, boundary stress-tests, semantic probes      |
| FORBIDDEN: Direct routing authority, safety bypasses, replacing formal proofs     |
+-----------------------------------------------------------------------------------+
```

---

## 3. Formal Restriction Rules by Domain

### 3.1 Lane 1: Constructive Control Plane (`SpherePOP` Substrate)
* **Mathematical Domain:** Non-commutative free monoid $\Sigma^*$ over primitive events $\Sigma = \{\text{Pop}, \text{Refuse}, \text{Bind}, \text{Collapse}\}$, verified over exact rational invariants ($\mathbb{Q}$).
* **Mandatory Invariants:**
  1. **Strict Lineage:** Every state transition $S_t \to S_{t+1}$ must map to an append-only event trace $H$ verifiable via deterministic replay (`exp_equiv.py`).
  2. **Explicit Obstruction Logging:** Any blocked route, causal mask violation, or cross-bridge rejection in `ndh-kin-bridge` must emit a typed `Refuse(reason_code, dependency_hash)` event rather than failing silently.
  3. **Cache Validity Hashing:** Retained KV-cache states (`exp_cache.py`) are valid *if and only if* their upstream `Bind` dependency tree matches the current declared program graph.
* **Hard Restrictions (Prohibited Operations):**
  * **NO IEEE-754 Floats in Verification:** Floating-point comparisons are banned inside `program.py` and `ledger.py` to prevent cross-hardware rounding drift.
  * **NO Left-Zero Erasure:** Operators satisfying $x \cdot y = x$ are strictly prohibited; no event may erase or compress prior trace history outside a certified `Collapse` quotient rule.

---

### 3.2 Lane 2: Stabilized Tensor Execution Plane (Neural Inference)
* **Mathematical Domain:** Continuous vector spaces $\mathbb{R}^d$ equipped with spectral lower bounds and causal masking.
* **Mandatory Invariants:**
  1. **Spectral Rank Floor:** During recursive inference or iterative refinement in `ndh-mimeograph-engine`, the effective rank $R_{\text{eff}}(H)$ of hidden state matrices must be monitored. If $\sigma_{\min}(H) < \epsilon$ (default $\epsilon = 1.5 \times 10^{-3}$), Tikhonov regularization ($H^\top H + \lambda I$) or orthogonal projection must be applied to prevent contraction collapse ($R_{\text{eff}} \to 1$).
  2. **Causal Masking as `Refuse` Projection:** Attention masks must reflect the declared `Refuse` boundaries from Lane 1, preventing uniform attention degeneration ($\frac{1}{n}\mathbf{1}\mathbf{1}^\top V$).
  3. **Scoped Compression:** Latent attention and Mixture-of-Experts (MoE) routing must be tagged in the ledger as `UNVERIFIED_APPROXIMATION` blocks, acknowledging that `SpherePOP` structural checks do not cover internal expert weights.
* **Hard Restrictions (Prohibited Operations):**
  * **NO Runtime Rational Matrix Multiplication:** Exact `fractions.Fraction` arithmetic is restricted to scalar invariants and verifier checks; tensor operations must remain in hardware-accelerated floating-point formats.
  * **NO Unbounded Self-Referential Loops:** Recursive model calls $x_{k+1} = F(x_k)$ cannot execute without an external step counter and spectral divergence check.

---

### 3.3 Lane 3: Quarantined Phenomenological Lane (Non-Dual Specifications)
* **Mathematical Domain:** Non-operational phenomenological models, fixed-point attractors, and conceptual specifications (`Stability_Map`).
* **Mandatory Invariants:**
  1. **Strict Directory & Runtime Quarantine:** Artifacts in this lane may only be ingested as read-only test prompts or external halting heuristics.
  2. **Externalized Halting Control:** If a non-dual stopping heuristic ("self-answering inquiry") is used to terminate an infinite meta-cognitive loop, termination must be executed by emitting a standard `Collapse` or `HALT` token in Lane 1—never by altering the internal topology of Lane 2.
* **Hard Restrictions (Prohibited Operations):**
  * **NO Indiscrete Topological Mapping:** Dissolving state boundaries ($\mathcal{T} = \{\emptyset, X\}$) inside active attention heads or routing tables is strictly forbidden.
  * **NO Epistemic Override:** Phenomenological coherence scores or "resonance" metrics cannot override a cryptographic `Refuse` event from Lane 1.

---

## 4. Boundary Handoff Matrix

| Transition | Source Lane | Target Lane | Permitted Data Payload | Validation Gate | Failure Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Compile & Bind** | Lane 1 (`program.py`) | Lane 2 (`models.py`) | Directed Acyclic Graph (DAG) of tensor shapes, masks, and seeds | Structural DAG & dependency hash check | Emit `Refuse`; abort forward pass |
| **Telemetry & Audit** | Lane 2 (`attn.py`) | Lane 1 (`ledger.py`) | Step hashes, scalar loss ($\mathbb{Q}$-quantized), $R_{\text{eff}}$ bounds | Checksum match against declared program | Flag checkpoint `TAINTED`; halt training |
| **Loop Termination** | Lane 3 (Heuristics) | Lane 1 (`session.py`) | Boolean `STOP_SIGNAL` + convergence delta | Step-budget & divergence verification | Ignore signal; enforce hard max-token cap |
| **Stress Testing** | Lane 3 (Quarantine) | Lane 2 (Sandbox) | Adversarial non-dual prompt sequences | Isolated sandboxed session (`exp_session.py`) | Discard session state; zero weight updates |

---

## 5. Summary Checklist for Fork Implementation

1. **Keep `kernel.py` pure:** Never import PyTorch tensors or floating-point heuristics into the event-history kernel.
2. **Enforce the `UNVERIFIED` tag:** Explicitly mark MoE and Latent Attention layers in `ndh-mimeograph-engine` so downstream consumers know where formal `SpherePOP` provenance ends.
3. **Monitor $\sigma_{\min}$ on recursive bridges:** Whenever `ndh-kin-bridge` passes outputs back into an LLM context window repeatedly, enforce a spectral rank floor or context-window reset to prevent attractor collapse.
