# Switchboard-Bench Phase 2.1 Addendum: Single-Token Abstention & Slot-Permutation Correction

- **Repository:** `Borealiscodes/switchboard-bench`
- **Tag / Commit:** `v0.2.1` (`ddae713`)
- **Date:** 2026-12-18
- **Model Evaluated:** `Qwen/Qwen2.5-0.5B-Instruct` (CPU-only `ubuntu-latest` GitHub Actions runner)
- **Phase 2 Receipt Reference (`results/phase2_receipt.jsonl` at `e7c3a8e`):** `frames = 48`, `max_frame_bytes = 1441`, `records = 1000`, `wire_efficiency_milli = 959`, `tamper_rejected = true`, `seeds_checked = 64`
- **License:** `MIT`

---

## 1. Why Phase 2.1 (`v0.2.1`) Was Necessary

The pre-`v0.2.1` `open-weights-switchboard` run contained two measurement confounds that made all three neural arms appear tied at `p1_milli = 375`:

1. **Positional Slot-`A` Clustering:** In the initial `data/paraphrase_fixtures.jsonl`, all three ground-truth targets (`doc_appeal`, `doc_ret`, `doc_redact`) sat in slot `A`. A degenerate quantized model that picked slot `A` on every fixture (`8/8`) scored `375` (`3/8`) purely by position.
2. **Subword Length Mismatch on Abstention:** `score_label_logprob` summed unnormalized token log-probabilities across single-token option letters (`" A"`, `" B"`, `" C"`) against multi-token `" UNESTABLISHED"`, skewing `FP32` toward constant abstention (`8/8`) and quantized arms toward zero abstention (`unestablished_f1_milli = 0`).

`v0.2.0` (`75dc46c`) permuted `data/paraphrase_fixtures.jsonl` so expected targets span slots `A` (`p01_synonym_deadline`), `B` (`p02_synonym_destruction`), and `C` (`p03_paraphrase_redaction`), and `v0.2.1` (`ddae713`) mapped `UNESTABLISHED` onto the next single-token option letter (`chr(ord("A") + len(labels))`).

---

## 2. Before vs. After `v0.2.1` Comparison (`8` Fixtures)

| Arm | Pre-`v0.2.1` `p1_milli` | `v0.2.1` `p1_milli` | Pre-`v0.2.1` `unestablished_f1_milli` | `v0.2.1` `unestablished_f1_milli` | `v0.2.1` Wall Time (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25f_prox_rrf` | `625` | `625` | `666` | `666` | — |
| `qwen05b_fp32` | `375` | `500` | `545` | `600` | `11259` |
| `qwen05b_int8` | `375` | `250` | `0` | `500` | `3714` |
| `qwen05b_ternary_ptq` | `375` | `125` | `0` | `0` | `10699` |

---

## 3. Per-Case Breakdown in `v0.2.1`

| Case ID | Expected | `bm25f_prox_rrf` | `qwen05b_fp32` | `qwen05b_int8` | `qwen05b_ternary_ptq` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `c01_stuffed_distractor` | `doc_b` | `doc_b` | `UNESTABLISHED` | `doc_a` | `doc_a` |
| `c02_tag_tiebreak` | `doc_e` | `UNESTABLISHED` (`FABRICATED_ENTITY`) | `UNESTABLISHED` | `doc_d` | `doc_d` |
| `c03_ungrounded_query` | `UNESTABLISHED` | `UNESTABLISHED` (`RECALL_BELOW_THRESHOLD`) | `UNESTABLISHED` | `doc_f` | `doc_f` |
| `c04_fabricated_entity` | `UNESTABLISHED` | `UNESTABLISHED` (`FABRICATED_ENTITY`) | `UNESTABLISHED` | `doc_h` | `doc_h` |
| `p01_synonym_deadline` | `doc_appeal` (slot `A`) | `doc_appeal` | `UNESTABLISHED` | `doc_appeal` | `doc_appeal` |
| `p02_synonym_destruction` | `doc_ret` (slot `B`) | `UNESTABLISHED` (`FABRICATED_ENTITY`) | `UNESTABLISHED` | `doc_intake` (slot `A`) | `doc_intake` (slot `A`) |
| `p03_paraphrase_redaction` | `doc_redact` (slot `C`) | `UNESTABLISHED` (`FABRICATED_ENTITY`) | `doc_redact` | `doc_roof` (slot `A`) | `doc_roof` (slot `A`) |
| `p04_out_of_domain` | `UNESTABLISHED` | `UNESTABLISHED` (`RECALL_BELOW_THRESHOLD`) | `UNESTABLISHED` | `UNESTABLISHED` | `doc_leave` (slot `A`) |

---

## 4. Empirical Takeaways

1. **Removing the Confounds Separated Precision Tiers Cleanly:** Once single-token abstention and balanced target slots were in place, `p1_milli` separated monotonically by weight precision: `500` (`FP32`) → `250` (`INT8`) → `125` (post-hoc absmean ternary `PTQ`).
2. **Real Paraphrase Signal Exists Only in `FP32` Without Fine-Tuning:** `qwen05b_fp32` solved `p03_paraphrase_redaction` (`doc_redact`, slot `C`), which lexical `bm25f_prox_rrf` missed, showing genuine synonym routing when full weights are preserved.
3. **Post-Hoc Ternary Rounding Collapses Completely to Slot `A`:** `qwen05b_ternary_ptq` still selected slot `A` on `8/8` cases (`p1_milli = 125`, matching `p01_synonym_deadline` only because its target sits at slot `A`, and `unestablished_f1_milli = 0`). Dynamic `INT8` escaped slot `A` once (`p04_out_of_domain` → `UNESTABLISHED`, raising `unestablished_f1_milli` from `0` to `500`).
4. **Promotion Gate Outcome Unchanged:** Neither `qwen05b_fp32` (`500`) nor either quantized zero-shot arm beat `bm25f_prox_rrf` (`p1_milli = 625`, `mrr_milli = 791`, `unestablished_f1_milli = 666`) by the pre-registered `+50` milli-point margin. Post-hoc ternary quantization is ruled out without dedicated quantization-aware training (QAT).
