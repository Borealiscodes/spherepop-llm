# Architectural Compatibility and Restriction Map: Integrating SpherePOP with `ndh-mimeograph-engine` and `ndh-kin-bridge`

**Author:** Borealis Serenity Hedling (`Borealiscodes`)  
**Date:** December 2026  
**License:** CC-BY-4.0 / MIT  
**Repositories:** `Borealiscodes/spherepop-llm`, `Borealiscodes/ndh-mimeograph-engine`, `Borealiscodes/ndh-kin-bridge`  

---

## Abstract

Integrating the `spherepop-llm` event-history calculus into the zero-float, air-gapped runtimes of `ndh-mimeograph-engine` and `ndh-kin-bridge` requires strict boundary enforcement. To preserve core invariants—including zero floating-point operations (`FP_OPS = 0`), local execution (`0 B` egress), non-interpolation of testimony ($H^1 \neq 0$), and `PersonaZero` safety guards—this preprint defines a four-plane separation of concerns and a cellular sheaf restriction map.

---

## 1. Substrate Comparison & The Core Hazard

The integration bridges three systems with distinct operational domains:
* **`spherepop-llm`:** Program construction, PyTorch/autograd training, and symbolic event histories (`Bind`, `Pop`, `Refuse`, `Collapse`).
* **`ndh-mimeograph-engine`:** Air-gapped witness DAGs, Q16.16 fixed-point arithmetic, and verbatim testimony preservation (`UNESTABLISHED` guards).
* **`ndh-kin-bridge`:** Dynamical kinematics, M4ND4L0R4 salience vectors, Lie bracket commutators $[A,B]$, and local LLM logit steering.

### The Incompatibility Hazard
While `spherepop-llm` contains a discrete, order-sensitive **Event-History & Verifier Layer** (`kernel.py`, `program.py`), it also relies on a continuous **Tensor Execution & Training Layer** (`scalar.py`, `train.py`) utilizing PyTorch float tensors and reverse-mode AD. Allowing tensor training code to bleed into the edge runtimes violates bit-exact hash parity (`MEM8`), footprint limits (`< 1.0 MB`), and the Dual-Ledger firewall.

---

## 2. Four-Plane Separation of Concerns

To isolate incompatible mathematical assumptions, the architecture is partitioned into four planes:

1. **Plane 0: Offline Build & Verification (Workstation Only)** — PyTorch training, basis calibration, exact source probes (`probe.py`, `exp_cache.py`), and Lean 4 formal proofs. *Never deployed to edge.*
2. **Plane 1: Deterministic Event Substrate & Ledger 1 (Zero-Float Q16.16 Core)** — SpherePOP history core (`Bind`, `Pop`, `Refuse`), `WitnessLedger` DAG, and Q16.16 cellular sheaf coboundary engine ($\delta_e, L_{\mathcal{F}}$). Outputs immutable SHA-256 receipts.
3. **Plane 2: Checked Observation & Logit Steering Bridge (SpherePOP Collapse Layer)** — Read-only `Collapse` projection, Aitchison `clr` logit centering, M4ND4L0R4 masks, and prefix-trie FSM for deterministic logit suppression.
4. **Plane 3: Ungated Local Weights & Sensory Projection (Ledger 2)** — Local GGUF models (`0.5B–8B` via Ollama/llama.cpp over loopback `127.0.0.1`) and offline HTML/audio zine renderers.

---

## 3. Cellular Sheaf Restriction Maps

The unified system is modeled as a cellular sheaf $\mathcal{F}$ over an interaction graph $G = (V, E)$, mapping distinct vertex stalks through edge restriction maps $\mathcal{F}_{u \trianglelefteq e}$ that strip away incompatible representations.

* **Edge $e_1$ ($v_{\text{pop}} \leftrightarrow v_{\text{wit}}$):** Projects SpherePOP history operators (`Bind`, `Pop`, `Refuse`) onto the `WitnessLedger` DAG while discarding PyTorch tensor pointers and autograd tapes. The coboundary discrepancy $\delta_{e_1} = 0$ verifies tamper-evident construction histories.
* **Edge $e_2$ ($v_{\text{wit}} \leftrightarrow v_{\text{kin}}$):** Maps coboundary energies ($H^1 \neq 0$) from witness ledgers into Q16.16 kinematic stimulus vectors, **intentionally preserving** archive contradictions ($E_{\text{cob}} > 0$) to suppress overconfident LLM claims via information gain scaling ($J_{\text{IG}}$).
* **Edge $e_3$ ($v_{\text{pop}} \times v_{\text{kin}} \to v_{\text{llm}}$):** Translates SpherePOP `Refuse` records into $-\infty$ pre-softmax logit masks combined with M4ND4L0R4 salience weights, emitting a cryptographically bound `Collapse` receipt to local inference engines.

---

## 4. Key Adopted Mechanisms

1. **Stateful Prefix-Trie Constrained Decoding:** Replaces single-token `logit_bias` and post-hoc regex auditing with multi-token `Refuse`-driven prefix-trie FSM masking in `session.py`.
2. **Verifiable `Collapse` Receipts (`BM-LLM-01`):** Ensures local LLM steering observes `Ledger 1` state in read-only fashion, signing every generated commentary block without permitting back-channel mutations.
3. **Tamper-Evident Graph Verification:** Adapts `exp_equiv.py` logic to validate rule-evaluation order and application profiles in $O(N)$ integer operations on ARM64 hardware.
4. **Offline Probe Quarantining:** Keeps `probe.py` and `exp_cache.py` bounded to Plane 0 for KV-cache and basis calibration, exporting only static integer tables to edge runtimes.

---

## 5. Summary Matrix: Adoption vs. Quarantine

| `spherepop-llm` Component | Target Plane | Integration Verdict | Invariant Preserved |
| :--- | :--- | :--- | :--- |
| `kernel.py` (`Bind`, `Pop`, `Refuse`, `Collapse`) | **Plane 1 & 2** | **ADOPT (Zero-float JS / Rust)** | Pure discrete state transitions; unifies DAGs and read-only collapse receipts. |
| `program.py` (Declarative program verifier) | **Plane 1** | **ADOPT (Integer verifier)** | Separates construction provenance from Q16.16 execution. |
| `session.py` (Bounded decoding & `Refuse` masks) | **Plane 2** | **ADOPT (Prefix-trie FSM)** | Upgrades single-token steering to multi-token structural masking. |
| `ledger.py` (Checkpoint tracking) | **Plane 0 & 1** | **ADOPT (Align with `MEM8`)** | Binds offline basis hashes to runtime collapse observations. |
| `probe.py` & `exp_cache.py` (Source probes & cache rules) | **Plane 0 Only** | **QUARANTINE TO BUILD-TIME** | Excludes heavy dependencies (`numpy`/`torch`) from `< 1 MB` runtime. |
| `scalar.py`, `models.py`, `attn.py`, `train.py` (PyTorch/training) | **Plane 0 Only** | **STRICTLY EXCLUDE** | Violates `FP_OPS = 0`, footprint limits, and ledger immutability. |

---

## 6. Immediate Next Steps

1. Draft `profiles/sovereign_edge_profile.json` mapping SpherePOP operators to `WitnessLedger` event schemas with `FP_OPS = 0` constraints.
2. Implement `src/spherepop_collapse_guard.js` as a zero-dependency ESM prefix-trie mask prototype compatible with `ndh-mimeograph-engine` and `ndh-kin-bridge`.
3. Execute benchmark `BM-POP-01` to verify structural rejection of tampered ledger histories and valid SHA-256 receipt generation.
