# Switchboard-Bench Phase 1 & Phase 2 Empirical Report: Lexical Routing, Zero-Float Oracle Parity, and Quantized Log-Probability Collapse

- **Repository:** `Borealiscodes/switchboard-bench`
- **Date:** 2026-12-18
- **Model Evaluated:** `Qwen/Qwen2.5-0.5B-Instruct` (CPU-only `ubuntu-latest` GitHub Actions runner)
- **License:** `MIT`

---

## Abstract

We report Phase 1 and Phase 2 results for `switchboard-bench`, a minimal zero-float (`FP_OPS = 0`) benchmark comparing deterministic field-weighted lexical retrieval (`BM25F` + ordered-bigram proximity + competition-ranked `RRF`, `k = 60`) against constrained log-probability routing with `Qwen/Qwen2.5-0.5B-Instruct` (`FP32`, dynamic `INT8`, and post-hoc absmean ternary `{-s, 0, +s}`). Across 8 synthetic and paraphrase fixtures, `bm25f_prox_rrf` achieved `p1_milli = 625` (`5/8`), `mrr_milli = 791`, `unestablished_f1_milli = 666`, and zero surviving fabricated entities (`fabricated_surviving = 0`, `fabricated_caught = 4`). All three `0.5B` neural arms scored `p1_milli = 375` (`3/8`), failing the pre-registered `+50` milli-point (`+5.0` percentage point) promotion gate over `bm25f_prox_rrf`. Inspection of per-case predictions exposes two concrete failure modes: option-order collapse onto slot `A` after quantization and length mismatch in summed multi-token log-probabilities.

---

## 1. Phase 1 Results (`data/fixtures.jsonl` + `data/paraphrase_fixtures.jsonl`)

| Arm | Cases | `p1_milli` | `mrr_milli` | `unestablished_f1_milli` | Wall Time (`ms`) | Observed Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `bm25f_prox_rrf` | `8` | `625` | `791` | `666` | — | Passed `c01_stuffed_distractor`, `c03_ungrounded_query`, `c04_fabricated_entity`, `p01_synonym_deadline`, `p04_out_of_domain` |
| `qwen05b_fp32` | `8` | `375` | — | `545` | `11140` | Predicted `UNESTABLISHED` on all `8/8` cases (`3/3` true abstentions, `0/5` routed items) |
| `qwen05b_int8` | `8` | `375` | — | `0` | `3641` | Predicted slot `A` on all `8/8` cases (`0` abstentions) |
| `qwen05b_ternary_ptq` | `8` | `375` | — | `0` | `10633` | Predicted slot `A` on all `8/8` cases (`0` abstentions) |

### 1.1 Diagnostic Findings

1. **Positional Slot-`A` Collapse Masks as Paraphrase Accuracy:** In `data/paraphrase_fixtures.jsonl`, the ground-truth target for `p01_synonym_deadline` (`doc_appeal`), `p02_synonym_destruction` (`doc_ret`), and `p03_paraphrase_redaction` (`doc_redact`) was placed first (`slot A`). Both `qwen05b_int8` and `qwen05b_ternary_ptq` selected `slot A` on every single fixture (`8/8`), scoring `375` solely by position while failing both `UNESTABLISHED` cases (`unestablished_f1_milli = 0`). Balanced label permutation across slots (`A`/`B`/`C`) is required in any follow-up benchmark.
2. **Lexical Misses Are Narrow and Inspectable:** `bm25f_prox_rrf` missed `p02_synonym_destruction` and `p03_paraphrase_redaction` because queries used synonyms (`shredded` vs. `disposal`, `hiding private names` vs. `strip personal identifiers`), and missed `c02_tag_tiebreak` only when tag signals were disabled.
3. **Hard Span Gating Holds Independently of Ranker Quality:** `abstention_gate.py` trapped `4` ungrounded/fabricated entity outputs (`fabricated_surviving = 0`) across the 8-case suite.

---

## 2. Phase 2 Verification (`crates/ternary_oracle` & `src/run_phase2.py`)

Both CI jobs (`phase1-stdlib` and `phase2-oracle-and-framing`) passed on `ubuntu-latest`:

- **Zero-Float `#![no_std]` Rust Crate (`crates/ternary_oracle`):** Compiled with `#![forbid(unsafe_code)]` and `#![deny(clippy::float_arithmetic)]` (`cargo test --release`, `11s`), verifying dual-rail fault detection `(r_pos & r_neg) | (i_pos & i_neg) != 0` across `1,000` seeds, `64`-seed complex real-part `POPCNT` dot-product parity against schoolbook arithmetic, saturating `Q16.16` multiplication bounds, and tableless IEEE 802.3 CRC32 (`0xCBF43926` on `b"123456789"`).
- **Cross-Runtime Parity & `1450 B` Framing (`src/run_phase2.py`):** Verified bit-exact parity across all `64` seeds in Python integer arithmetic, packed `1,000` synthetic records into `SWB1` frames bounded at `<= 1450 B` with wire efficiency `>= 900` milli (`>= 90%`), and rejected single-bit payload tampering via CRC32.

---

## 3. Decision Under Pre-Registered Gate

Under the repository's Phase 1 rule (requiring a neural router to beat `bm25f_prox_rrf` by at least `+50` milli-points without losing abstention reliability), **none of the zero-shot `Qwen2.5-0.5B-Instruct` arms qualify for promotion**. Deterministic `bm25f_prox_rrf_plus_tag` paired with `abstention_gate.py` remains the active baseline.
