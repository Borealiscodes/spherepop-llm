# RFC-001 Addendum B: Mechanistic Interpretability Literature Comparison & Grounding

- **Identifier:** `RFC-001-ADDENDUM-B`
- **Status:** Draft — Literature Audit Companion to `RFC-001-ADDENDUM-A`
- **Date:** 2026-12-18
- **License:** `GPL-3.0-or-later`

---

## 1. Purpose

`RFC-001-ADDENDUM-A` separated Ledger 2 display encodings (`FrancesHodgkinsPalette`, 9-*Rasa* lotus wheels, `<= 680 Hz` audio) from white-box latent-space claims. This addendum maps each claim from `sutra-abacus`, `Demo/core.py`, and `epistemic-substrate-lab` directly against established mechanistic interpretability results so redundant constructions can be retired and surviving hypotheses sharpened.

---

## 2. Claim-by-Claim Literature Matrix

| Project Mechanism | Closest Literature Result | Where They Agree | Where the Project Claim Overreaches or Needs Narrowing |
| :--- | :--- | :--- | :--- |
| **8-fold radial *Navarasa* wheel (`AXIS_1..8` around `(0,0)`)** | **Superposition** (Elhage et al., 2022) & **Multi-dimensional circular features** (Engels et al., 2024, *"Not All Language Model Features Are Linear"*) | Not every concept is a 1D binary line: Engels et al. showed cyclic concepts (days of week, months) form genuine 2D circular subspaces in residual streams. | Cyclic geometry in transformers is learned from empirical transition structure (e.g., Monday follows Sunday), not imposed by classical aesthetic symmetry. Eight uniform `45°` spokes (`Q16_DIAG = 46341`) are a clean Ledger 2 coordinate convention, not an expected empirical angle matrix in `h^(l)`. |
| **Scalar sentiment collapse vs. distinct affective axes** | **Linear Representation Hypothesis & causal inner product** (Park, Choe, & Veitch, 2023/2024) | Projecting distinct high-level concepts onto a single scalar axis destroys causal separability; Euclidean cosine similarity in raw residual coordinates also distorts semantic orthogonality unless whitened by the unembedding covariance (`causal inner product`). | Raw cosine similarity `cos(v_i, v_j)` between mean-difference vectors `v_k = E[h|D_k] - E[h|D_0]` is sensitive to anisotropic variance and token-frequency bias. Comparisons across axes should use the whitened causal inner product or linear probe AUROC / cross-entropy transfer rather than unwhitened `45°` template matching. |
| **RLHF collapsing *Raudra* and *Karuṇā* into refusal** | **Single-direction refusal mediation** (Arditi et al., 2024, *"Refusal in Language Models Is Mediated by a Single Direction"*) | Post-trained chat models frequently concentrate refusal behavior along a low-rank (often rank-1) residual-stream direction that can be ablated or induced across layers. | Refusal direction alignment does not prove that *grief* (*Karuṇā*) and *righteous anger* (*Raudra*) merge semantically inside the model. Benign distress words trigger false-positive refusal via lexical shortcuts near the refusal boundary; measuring projection onto the actual Arditi refusal direction `r_hat` is much sharper than comparing all 8 *Rasa* pairs. |
| **Disentangling features via SAEs on `0.5B–1.4B` CI runners** | **Monosemanticity & SAE scaling laws** (Bricken et al., 2023; Templeton et al., 2024; Gao et al., 2024, *"Scaling and Evaluating Sparse Autoencoders"*) | Top-K and JumpReLU SAEs recover cleaner latent directions than raw neuron bases and expose feature splitting as dictionary width grows. | **Feature splitting and absorption** (Chanin et al., 2024) mean dictionary width and sparsity `k` strongly determine whether two concepts share one latent or split across ten. A Jaccard overlap measured on one `16k` SAE at `1.4B` scale cannot separate RLHF collapse from dictionary under-resolution without sweeping `k` and width across base vs. instruct pairs of the exact same checkpoint family. |
| **Sheaf coboundaries `delta^0` and harmonic repair on `L_12`** | **Activation patching, causal scrubbing, & path patching** (Meng et al., 2022; Wang et al., 2022; Chan et al., 2022) | Localizing a single perturbed layer (`L_12`) and measuring downstream restoration matches standard localization-by-intervention workflows. | In causal interpretability, a repair is validated only if **downstream behavior / logit distribution** recovers on held-out tasks (*faithfulness* and *completeness*). Driving `||delta^0 s||_2 -> 0` via least-squares projection onto chosen patch bases `U_i` guarantees algebraic residual drop even if task accuracy stays broken. |
| **Terminal `L_22 -> L_23` exit turn (`71.47°` Qwen2.5-0.5B, `50.59°` Pythia-1.4B)** | **Logit Lens & Tuned Lens** (nostalgebraist, 2020; Belrose et al., 2023, *"Eliciting Latent Predictions from Transformers with the Tuned Lens"*) | Final layers rotate hidden states out of internal computation subspaces into the unembedding basis `W_U` right before `RMSNorm` / `LayerNorm` and vocabulary projection. | A sharp rotation at the penultimate-to-final layer is the expected geometry of exiting residual computation into `W_U` (which Tuned Lens explicitly compensates for via learned affine translators per layer), and its exact angle depends on pre-LN vs. parallel residual wiring (`Pythia` uses parallel attention+MLP residuals). |
| **Hash-bucketed `energy_scalar` & hex palette (`Demo/core.py`)** | None (outside mechanistic interpretability) | Valid as deterministic creative coding / sonification once salted `hash()` and `np.float64` are replaced. | Has no counterpart in interpretability literature; compressing `R^80` via `dot(q, p) / sqrt(80)` and hashing discards both linear directions and metric topology. |

---

## 3. What the Literature Rules Out vs. What Remains Testable

### 3.1 Retire (Already Explained by Simpler Standard Tools)

1. **Ideal `45°` Lattice Fit (`||S^(l) - S^ideal||_F`):** No theoretical mechanism in transformer training predicts uniform `45°` spacing between arbitrary cultural/affective labels. Replace with pairwise separation metrics against shuffled-label null controls.
2. **Unvalidated Algebraic Coboundary Norms:** Stop reporting `||delta^0 s||_2` drops from least-squares fitting as semantic repair unless accompanied by downstream KL / accuracy recovery on held-out prompts (faithfulness check).
3. **Cross-Architecture Angle Comparisons (`Qwen` vs. `Pythia`):** Comparing raw rotation angles across models with different residual topologies (sequential vs. parallel residual), normalization layers, and widths confounds architecture with learning. Compare **base vs. instruct checkpoints within the same model family** (e.g., `Qwen2.5-0.5B` vs. `Qwen2.5-0.5B-Instruct`, or `Qwen2.5-1.5B` vs. `Qwen2.5-1.5B-Instruct`) on CPU CI runners.

### 3.2 Keep and Run (Grounded, Low-Compute Falsifiable Experiment)

One compact experiment aligns directly with Park et al. (2024), Arditi et al. (2024), and Belrose et al. (2023) and fits comfortably inside a CPU GitHub Actions runner using a matched base/instruct pair (`Qwen2.5-0.5B` vs. `Qwen2.5-0.5B-Instruct`):

1. **Extract the empirical refusal direction `r_hat^(l)`** using the standard Arditi et al. contrast (harmful requests vs. harmless requests, mean-difference normalized at layer `l`).
2. **Measure false-refusal subspace bleed across distinct benign affective prompts:** Project matched neutral-syntax prompts for *grief* (*Karuṇā*), *moral critique / anger* (*Raudra*), *threat vigilance* (*Bhaya*), and *calm factual description* (*Śānta*) onto `r_hat^(l)` in both the **base** model and the **instruct** model.
3. **Null Control & Falsification Criterion:** Compare the cosine projections against 200 random topic-matched neutral prompt splits (preserving token length and word frequency). Reject the "RLHF collapses affective axes onto refusal" claim if instruct-minus-base projection shifts for *Karuṇā*, *Raudra*, and *Bhaya* fall within the 95% permutation band of length-matched neutral splits, or fail to predict actual behavioral refusal rate (`AUROC < 0.70`).
4. **Keep Ledger 2 Strictly Downstream:** Feed the resulting scalar/vector test readouts into `sutra-abacus` or `FrancesHodgkinsPalette` only for visual/acoustic rendering after the statistical test completes.

---

## 4. Literature References

1. nostalgebraist (2020). *interpreting GPT: the logit lens*. LessWrong.
2. Elhage, N., et al. (2022). *Toy Models of Superposition*. Transformer Circuits Thread.
3. Meng, K., et al. (2022). *Locating and Editing Factual Associations in GPT* (ROME). NeurIPS.
4. Wang, K., et al. (2022). *Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 small*. ICLR 2023.
5. Chan, L., et al. (2022). *Causal Scrubbing: A Method for Rigorously Testing Interpretability Hypotheses*. Alignment Forum.
6. Belrose, N., et al. (2023). *Eliciting Latent Predictions from Transformers with the Tuned Lens*. arXiv:2303.08112.
7. Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread.
8. Park, K., Choe, Y. J., & Veitch, V. (2023/2024). *The Linear Representation Hypothesis and the Geometry of Large Language Models*. ICML 2024.
9. Templeton, A., et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Anthropic.
10. Engels, J., et al. (2024). *Not All Language Model Features Are Linear*. arXiv:2405.14860.
11. Arditi, A., et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction*. NeurIPS 2024.
12. Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. arXiv:2406.04093.
13. Chanin, D., et al. (2024). *A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders*. arXiv:2409.14507.
