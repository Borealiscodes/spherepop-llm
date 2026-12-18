# RFC-001 Addendum A: Separation of Concerns Across Latent Spaces, Model Tiers, and Deterministic Renderers

- **Identifier:** `RFC-001-ADDENDUM-A`
- **Status:** Draft — Standalone Architectural & Methodological Boundary
- **Date:** 2026-12-18
- **Audited File:** `Borealiscodes/NDH-Canvas-Adapter-Enhanced/Demo/core.py` (83 lines, `main` branch)
- **License:** `GPL-3.0-or-later`

---

## 1. Core Boundary

Keep `NDH-Canvas-Adapter-Enhanced/Demo/core.py` strictly as a downstream, deterministic aesthetic renderer (**Ledger 2**). Do not treat hex palettes, hash-bucketed energy scalars, or restriction maps built over hand-authored taxonomies as evidence about a transformer's internal latent space.

---

## 2. Code Audit: `NDH-Canvas-Adapter-Enhanced/Demo/core.py`

Direct inspection of `Demo/core.py` identifies three structural properties separating creative rendering math from latent-space measurement:

1. **Constant Identity Metric:** `self.g` is initialized as `np.eye(80, dtype=np.float64)` and only touched by `0.5 * (self.g + self.g.T)`. Its trace invariant `np.trace(self.g)` is always `80.0` regardless of input data.
2. **Scalar Bottleneck Before Color Zoning:** `compute_tessellation_zone` compresses an 80D vector into a single scalar `energy_scalar = np.dot(q, p) / np.sqrt(80.0)`, maps it onto the circle `(0.5 * sin(e) + 0.5, 0.5 * cos(e) + 0.5)`, and picks one of six `FrancesHodgkinsPalette` swatches (`0..5`) via `abs(hash(energy_scalar)) % 6`.
3. **Cross-Process Non-Determinism and Topology Loss:** Python's built-in `hash()` is randomized per process via `PYTHONHASHSEED`, and `np.float64` / `sin` / `cos` violate `FP_OPS = 0`. Hashing `energy_scalar` also breaks neighborhood continuity: two nearly identical vectors can land in unrelated swatch buckets across runs. Once replaced with fixed hashing and integer math, this works cleanly as a visual zoning toy and carries zero information about learned neural representations.

---

## 3. Model Access Tiers: Commercial APIs vs. CI Runners vs. 70B Open Weights

Standard GitHub-hosted `ubuntu-latest` runners have no GPU, limited RAM (~16 GB on public repositories), and ~14 GB of free disk after image overhead. Practical CPU-only probing in CI tops out at roughly **0.5B–3B** dense open weights (or ~7B–8B quantized for forward-only passes under tight wall-clock limits). Each tier supports a distinct class of claims:

| Tier | Accessible Signals | Valid Claims | Invalid / Blocked Claims |
| :--- | :--- | :--- | :--- |
| **Commercial API LLMs** | Input/output text, occasional top-k logprobs, latency, tool/system boundaries | Black-box behavioral audits (abstention rates, schema compliance, multi-turn refusal consistency) | Any claim about residual-stream geometry, attention heads, layer twists, or SAE latents |
| **CI-Scale Open Weights (~0.5B–3B CPU)** | Exact weights, full residual streams `h^(l)`, pre-softmax logits, attention maps, public SAEs | Verification of harness plumbing, hook correctness, metric identities, and small-model pilot behavior | Assuming measured angles, circuit sparsity, or RLHF geometry transfer unchanged to 70B+ models |
| **70B+ Open Weights (Multi-GPU)** | Full white-box access at high width and depth (`d_model >= 8192`, 80 layers) | Whether multi-hop circuits, persona/affect directions, and superposition scaling persist at larger width | Assuming findings hold identically on proprietary post-training stacks or uninspected architectures |

Under superposition and cross-scale Sparse Autoencoder (SAE) behavior, wider models pack far more features along nearly orthogonal directions and split coarse concepts that appear fused at 0.5B–1.5B scale. Apparent feature collapse on a 0.5B–1.4B checkpoint can reflect limited capacity rather than a general property of preference tuning.

---

## 4. Legitimate Invariants vs. Diminishing-Return Constructions

### 4.1 Keep and Reuse (Legitimate)

- **Interface and Runtime Invariants:** `FP_OPS = 0`, `UNESTABLISHED` abstention gates, strict schema validation, and deterministic PRNG seeding (`FNV-1a` / `SplitMix64`) govern software contracts identically whether backed by a lookup table or a 70B model.
- **Downstream Aesthetic Projection (Ledger 2):** Mapping an already-computed state or ID onto `FrancesHodgkinsPalette`, a 9-*Rasa* lotus wheel, or `<= 680 Hz` Just Intonation intervals is valid for human-facing display and sonification when explicitly documented as a display encoding rather than a latent-space probe.
- **Pre-Registered Contrast Probes:** Testing a small, fixed behavioral contrast against randomized label permutations across layers yields a clean, falsifiable signal.

### 4.2 Freeze or Stop Expanding (Low Signal / Non-Identifiable)

- **Expanding Hand-Authored Taxonomies:** Features under superposition emerge from corpus co-occurrence statistics rather than classical or custom ontology trees. Adding more named rings, tiers, or sub-taxonomies inflates prompt tokens and researcher degrees of freedom without creating corresponding monosemantic circuits in model weights.
- **Arbitrary Restriction Maps and Forced Sheaf Gluing:** A sheaf coboundary `delta^0 s = rho_{v_j -> e}(s_j) - rho_{v_i -> e}(s_i)` is informative only when restriction maps `rho` are canonical (such as shared subspace projections or actual model weight maps like `W_OV` and `W_U`). Choosing arbitrary patch bases `U_i` or applying least-squares repair over arbitrary tags guarantees `||delta^0 s||_2 -> 0` as an algebraic property of least squares rather than semantic consistency inside the model.
- **Single-Seed Layer-Twist Constants on CI Runners:** Exact inter-layer angles depend on normalization placement (e.g., pre-LN vs. parallel residuals in Pythia), RoPE scaling, width, and checkpoint step. Accumulating single-seed angle logs on 0.5B–1.4B CPU runners adds little signal beyond one multi-seed run paired with shuffled-label controls.

---

## 5. Operational Rules for Future Revisions

1. Label palette, mandala, and audio mappings explicitly as **Ledger 2 display encodings** with no bidirectional feedback into model probes.
2. Replace `hash(energy_scalar)` and `np.float64` trigonometry in `Demo/core.py` with fixed-width integer hashing and `Q16.16` lookup tables if deterministic replay is needed across processes.
3. Restrict GitHub Actions CI (`0.5B–3B` CPU) to software regression, hook verification, and shuffled-control pilot checks; reserve cross-scale geometric claims for multi-GPU runs on larger checkpoints.
4. Require any new sheaf coboundary test to define canonical restriction maps derived directly from model parameters or shared schema keys before interpreting residual norm drops.
