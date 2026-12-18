# Switchboard Benchmark Blueprint (Phase 1 & Phase 2)

- **Status:** Draft — Standalone Repository Blueprint (`< 50 KB` source, zero media blobs)
- **Date:** 2026-12-18
- **Target Hardware:** ARM64 Edge / Termux (`>= 250 MB` free disk gate) and CPU-only GitHub Actions runners (`ubuntu-latest`)
- **License:** `MIT` or `GPL-3.0-or-later` (set once at repository init)

---

## 1. Purpose & Design Rules

This blueprint turns the surviving primitives audited across `sutra-abacus`, `Witness-Substrate-Lab`, `8b-is/memnet`, `8b-is/ayeos`, `8b-is/smart-tree`, and `8b-is/crabcc` into a clean, self-contained experiment repository with plain engineering names.

### Rules Enforced From Commit 1

1. **Plain Names Only:** Name functions after what they compute (`bm25f_score`, `check_edge`, `map_schema`, `verify_bitplanes`). Keep mythology, palette swatches, and audio synthesis strictly outside test code (optional downstream display only).
2. **Zero Binary Media in Git:** No `.mp3`, `.pdf`, or compiled binaries committed to history. Enforce shallow clones (`--depth 1`) and a `< 100 KB` source ceiling.
3. **Zero-Float Core Invariants (`FP_OPS = 0`):** All integer routing, scoring thresholds, saturating `Q16.16` math (`1.0 = 65536`), and bit-plane checks use integer arithmetic only.
4. **Gate Phase 2 Behind Phase 1:** Do not implement packet coalescing or binary container headers unless at least one Phase 1 router beats the lexical `BM25F + proximity + RRF` baseline by the pre-registered margin.

---

## 2. Extracted Stable Primitives (Stripped of Lore Wrappers)

| Primitive | Upstream Origin | Plain Module Name | Core Invariant |
| :--- | :--- | :--- | :--- |
| Field-weighted `BM25F` + ordered-bigram / min-span proximity + `RRF (k = 60)` | `8b-is/memnet` (`retrieve_capsules_ranked`) | `src/bm25f_rrf.py` | Structured fields weighted `1.65x` vs. body `1.0x`; adjacent bigram bonus `+1.15`; `RRF` rank fusion with `k = 60` |
| Verbatim recall & zero-fabrication gate (`R_witness` and `|E_out \ E_src|`) | `Witness-Substrate-Lab` (`exp03` / `exp05`) | `src/abstention_gate.py` | Emits `UNESTABLISHED` on missing support; rejects any output where `|E_out \ E_src| > 0` |
| Dual-rail ternary bit-plane oracle | `8b-is/memnet` (`src/complex_ternary.rs`) | `crates/ternary_oracle/src/lib.rs` | `#![no_std]`, `#![forbid(unsafe_code)]`; traps invalid cells via `(r_pos & r_neg) | (i_pos & i_neg) != 0`; saturating `Q16.16` scaling |
| Zero-float enforcement & QAT training entry | `8b-is/ayeos` (`#![deny(clippy::float_arithmetic)]`) | `crates/ternary_oracle/` | Compiler-enforced ban on `f32`/`f64` inside the integer oracle crate |
| Fixed binary header + IEEE CRC32 framing *(Phase 2 only)* | `8b-is/smart-tree` (`MEM8 v1`) & `8b-is/memnet` (`1450B` MTU) | `crates/frame_codec/` | Fixed header scan without payload inflation; CRC32 integrity check; `1450 B` frame ceiling |

---

## 3. Repository Layout

```text
switchboard-bench/
├── README.md
├── .github/workflows/ci.yml
├── data/
│   └── fixtures.jsonl             # Synthetic + adversarial distractor routing queries
├── src/
│   ├── bm25f_rrf.py               # Python stdlib BM25F + bigram proximity + RRF (k=60)
│   ├── abstention_gate.py         # Exact span/ID verification & UNESTABLISHED gate
│   ├── run_phase1.py              # Phase 1 falsification runner (stdlib + optional torch)
│   └── run_phase2.py              # Phase 2 wire/codec & bit-plane parity runner
├── crates/
│   └── ternary_oracle/
│       ├── Cargo.toml             # Zero external crates
│       └── src/lib.rs             # #![no_std], #![deny(clippy::float_arithmetic)]
└── tests/
    └── test_phase1_stdlib.py      # Runs offline in Termux with 0 extra packages
```

---

## 4. Phase 1: Switchboard Routing & Seam Falsification

Phase 1 evaluates whether a small quantized model (`Qwen/Qwen2.5-0.5B-Instruct` on CPU CI) used strictly as a constrained node/edge router outperforms strong non-neural retrieval.

### Experiment 1A — Constrained Switchboard vs. `BM25F + Proximity + RRF`

- **Task:** Given a query and `K` candidate neighbor IDs (`K = 8` and `K = 32`), including adversarial distractors that stuff query unigrams out of order in body text, output either one valid candidate ID from the adjacency list or `UNESTABLISHED`.
- **Decoding Constraint:** Mask logits at decode time so only valid candidate IDs and `UNESTABLISHED` can be emitted (no free-form prose).
- **Arms:**
  1. `unigram_bm25` (sanity floor expected to fail on stuffed distractors)
  2. `bm25f_prox_rrf` (`1.65x` structured fields + ordered bigram `+1.15` + min-span proximity + `RRF k=60`, **affective/VAD weight OFF**)
  3. `bm25f_prox_rrf_plus_tag` (identical to Arm 2, **with discrete axis/VAD tag term ON**, isolating whether affective tags help or add noise)
  4. `qwen05b_bf16` (CPU reference)
  5. `qwen05b_int8` (INT8 quantized baseline)
  6. `qwen05b_ternary_ptq` vs. `qwen05b_ternary_qat` (`{-1, 0, +1}` post-hoc rounding vs. quantization-aware fine-tuned router)
- **Metrics:** Top-1 accuracy (`P@1`), `MRR`, `NDCG@3`, `UNESTABLISHED` F1, and median per-query latency (`µs` / `ms`).
- **Falsification Criteria:**
  - Drop the affective/VAD tag term if Arm 3 fails to beat Arm 2 on held-out queries (`p >= 0.05`, paired bootstrap).
  - Drop the ternary LLM router if Arm 6 fails to beat Arm 2 (`bm25f_prox_rrf`) by at least `+5.0` percentage points on combined `P@1` and `UNESTABLISHED` F1, or trails `qwen05b_bf16` by more than `10.0` percentage points after QAT.

### Experiment 1B — Translation Seams Across Two Meshes

- **Task:** Route queries from Mesh 1 (structured statutory/metadata fields) into Mesh 2 (separate conceptual cluster IDs) across held-out query pairs.
- **Arms:**
  1. Explicit shared-ID lookup table (`map_schema`)
  2. Unaligned raw vector cosine lookup
  3. Orthogonal linear Procrustes alignment matrix `W` fit on `N = 200` anchor pairs and evaluated strictly on held-out pairs
- **Metric:** Held-out `Recall@5` and seam latency.
- **Falsification Criterion:** Reject the learned linear seam `W` if held-out `Recall@5` fails to beat both unaligned cosine lookup and `map_schema` (`p >= 0.05`, paired bootstrap).

### Experiment 1C — Zero-Fabrication Output Gate

- **Task:** Run `R_witness` and fabricated-entity count `|E_out \ E_src|` across all Phase 1 arms, comparing constrained ID + verbatim span output against unconstrained generation.
- **Falsification Criterion:** Fail any configuration with `|E_out \ E_src| > 0` (any ungrounded ID, statute, or date emitted).

---

## 5. Phase 2: Binary Framing & Ternary Oracle Parity *(Unlocked Only After Phase 1)*

Execute Phase 2 only for arms that survive Phase 1 falsification.

### Experiment 2A — Dual-Rail Ternary Bit-Plane Reference Parity

- **Setup:** Implement the pinned dual-rail bit-plane representation `(r_pos, r_neg, i_pos, i_neg)` in `crates/ternary_oracle/src/lib.rs` with zero external crates and `#![deny(clippy::float_arithmetic)]`.
- **Checks:**
  1. Fault trap: assert `(r_pos & r_neg) | (i_pos & i_neg) != 0` rejects every injected single-bit corruption across 1,000 deterministic seeds.
  2. Saturating `Q16.16` arithmetic: assert boundary inputs (`i32::MIN`, `i32::MAX`, `0`, `±1`) saturate rather than wrap.
  3. Cross-runtime parity: verify bit-exact agreement between Rust (`cargo test --release` in CI) and Python (`src/run_phase2.py` in Termux) across 256 test vectors.
- **Falsification Criterion:** Fail Phase 2A on any single mismatch (`0` tolerance) or any linked soft-float symbol (`__adddf3`, `__muldf3`, `__addsf3`, `__mulsf3`) in the compiled binary.

### Experiment 2B — Header-Only Scan & `1450 B` Frame Packing

- **Setup:** Pack `1,000` synthetic routing records (`<= 160 B` each) into fixed-header CRC32 containers coalesced under a `1450 B` frame limit (zero fragmentation).
- **Metrics:** Header-only scan latency (without decompressing payloads), frame count, wire efficiency (`payload_bytes / total_wire_bytes`), and corrupted-CRC rejection rate.
- **Falsification Criterion:** Reject binary framing if wire efficiency drops below `90%`, any frame exceeds `1450 B`, or any single-byte bit flip passes CRC32 validation.

---

## 6. Edge & CI Execution Workflow

```bash
# Termux ARM64 (0 extra packages, < 50 KB working tree)
python3 -m unittest discover -s tests -v
python3 src/run_phase1.py --fixtures data/fixtures.jsonl --stdlib-only

# GitHub Actions CI runs Rust oracle + optional 0.5B CPU comparison,
# keeping Termux free of Rust/PyTorch installs.
```
