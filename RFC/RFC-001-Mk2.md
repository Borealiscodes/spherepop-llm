# RFC-001 Mk2: Stateless Capsule Composition Across Spatial Semantic Meshes

- **Identifier:** `RFC-001-MK2`
- **Status:** Draft — Progressive Blinded Examination
- **Date:** 2026-12-18
- **Primary Specimen:** `Borealiscodes/sutra-abacus` (`v0.3.0`, `#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`)
- **License:** `GPL-3.0-or-later` (matching `sutra-abacus`)

---

## 1. Blinding & Scope Notice

This RFC is intentionally **blinded** to the internal source code, schemas, and specifications of the following repositories so they can be unblinded and audited progressively in later revisions:

1. `Borealiscodes/admissible-billiards` (referenced solely by its stated pedagogical role: admissible-future and dynamic-coherence mechanics)
2. `Borealiscodes/epistemic-verification-harness` (including `Audit/Audit.md`, referenced solely as a scaled-back verification harness)
3. `8b-is/memnet` (and downstream forks)
4. `8b-is/smart-tree`
5. `standardgalactic` memnet repositories/specifications

No claims in this revision depend on uninspected internals from those five targets. Each target is reserved as a separate unblinding stage in Section 6.

---

## 2. Summary

Treating `sutra-abacus` as a `g8t.is`-style Function Capsule (`#![no_std]`, `#![forbid(unsafe_code)]`, zero external crates, zero floating-point operations, within a `64 KiB` static budget) allows it to serve as a single deterministic humming vertex or candidate-transition node inside heterogeneous host topologies without merging repositories or violating layer boundaries.

Every host topology receives the same pure integer tuple (with stationary center return `return_pos = (0, 0)` along *Śānta*), while retaining full ownership of spatial layout, rendering, audio output, and trajectory rules.

---

## 3. Capsule Interface Contract

Exposed as a stateless integer transition pin suitable for typed-pin Snap-Circuits:

```text
step(seed: u64, cues_mask: u32, excl_count: u8, gate_flag: u8)
  -> (primary_axis: u8, secondary_axis: u8, h1_tension: u8,
      ring: u8, peak_x_q16: i32, peak_y_q16: i32, hz_1: u16, hz_2: u16)
```

### Invariants

- **Zero-Float Execution:** `FP_OPS = 0`; all coordinates use signed `Q16.16` integers (`1.0 = 65536`, diagonal `46341`).
- **Still Origin Return:** `return_pos = (0, 0)` holds on every transition; the capsule stores no cross-turn mutable state.
- **Explicit Abstention:** Triggering `gate_flag` routes to `AXIS_0` (*Śānta*, `(0, 0)`) and emits `UNESTABLISHED` rather than interpolating missing premises.
- **Acoustic Ceiling Preservation:** Capsule pitch outputs remain integers `<= 680 Hz`.

---

## 4. Symbiotic vs. Mutually Exclusive Boundary Matrix

| Host Topology | Role of `sutra-abacus` Capsule | Symbiotic Mechanism (Reinforcing) | Mutually Exclusive Boundary (Keep Separate) |
| :--- | :--- | :--- | :--- |
| **`zen-acoustic-thoughtboard`** | Single humming card / pin on the **Floor** constellation | Shares the 9 *Navarasa* threads, `<= 680 Hz` ceiling, and zero-egress JSON snapshot contract (`cloud_egress_bytes: 0`) | Thoughtboard uses a Lehmer PRNG (`(s * 48271n) % 2147483647n`) while `sutra-abacus` uses `FNV-1a` + `SplitMix64`; keep seed conversion explicit at the boundary |
| **3D Constellation Mesh** (luminance & birdsong clusters) | Single luminous star vertex emitting `(hz_1, hz_2)` on visit | Maps `ring` (`0..4`) to discrete luminance step and `(hz_1, hz_2)` to harmonic pitch while leaving cluster layout to the 3D host | Do not feed 3D camera state or floating-point force layouts back into the capsule's `i32` coordinates |
| **`admissible-billiards`** *(blinded — stated role only)* | Candidate transition generator tested against boundary rules | Capsule `(peak_x_q16, peak_y_q16)` and `h1_tension` propose a step; host admissibility rules accept, reflect, or prune future trajectories | Keep dynamic trajectory pruning outside the capsule so the capsule remains stateless (`return_pos = (0, 0)`) |
| **`standardgalactic/spherepop-llm`** | Leaf operator wrapped in `Bind` / `Pop` / `Refuse` / `Collapse` event history | `UNESTABLISHED` maps onto SpherePOP `Refuse` (recording inadmissibility with an explicit reason) separately from tensor execution | Do not merge capsule integer routing into PyTorch autograd or treat structural history checks as proof of semantic understanding |
| **`8b-is/kin.8b.is`** | Salience-index feeder into `M4ND4L0R4` 64-petal masks | Shares `#![no_std]`, `#![forbid(unsafe_code)]`, and `FP_OPS = 0` | Keep `kin-server` HTTP endpoints, model catalogs, and billing rails out of the capsule |
| **`Harbor-Lantern-Pocket-World` & `NDH-Pocket-World-Kidz`** | Ledger 1 discrete state toy driving Ledger 2 audio/relief | Preserves the strict Ledger 1 (`Q16.16` simulation) / Ledger 2 (read-only visual & audio) separation | Audio caps differ (`<= 680 Hz` in `sutra-abacus` and thoughtboard, `<= 760 Hz` in Harbor Lantern, `<= 780 Hz` in Kidz); apply the strictest ceiling (`680 Hz`) when composed |

---

## 5. Valid Synthesis Profiles

1. **Profile A — Contemplative Audit Node:**  
   `sutra-abacus` capsule -> `zen-acoustic-thoughtboard` JSON tile -> `SpherePOP` `Bind` / `Refuse` / `Collapse` receipt log.
2. **Profile B — Admissible Trajectory Filter:**  
   `sutra-abacus` capsule proposes `(primary_axis, ring, h1_tension)` -> host admissibility filter (`admissible-billiards`, pending unblinding) prunes illegal transitions -> 3D constellation mesh renders surviving paths as luminance and pitch.
3. **Profile C — Headless Verification Harness:**  
   `sutra-abacus` capsule wired inside a `g8t`-style Snap-Circuit and audited with visual and audio layers unmounted (`epistemic-verification-harness`, pending unblinding).

---

## 6. Progressive Unblinding Schedule

Each revision after `Mk2` unblinds one target at a time and updates Section 4 without rewriting prior baselines:

| Revision | Unblinded Target | Audit Question to Resolve |
| :--- | :--- | :--- |
| `RFC-001 Mk3` | `Borealiscodes/admissible-billiards` | Do integer reflection/admissibility rules accept `(peak_x_q16, peak_y_q16)` directly without float conversion? |
| `RFC-001 Mk4` | `Borealiscodes/epistemic-verification-harness` (`Audit/Audit.md`) | Which assertions overlap with `g8t` `sample_and_boundary80` checks versus adding distinct epistemic invariants? |
| `RFC-001 Mk5` | `8b-is/memnet` | How do capsule identifiers and `seed: u64` digests map onto context-addressed `.m8` capsules without leaking mutable state? |
| `RFC-001 Mk6` | `8b-is/smart-tree` | Can tree-level directory/symbol summaries feed `cues_mask: u32` deterministically? |
| `RFC-001 Mk7` | `standardgalactic` memnet | Where do `8b-is/memnet` and `standardgalactic` memnet agree, diverge, or conflict under sheaf coboundary (`H¹ != 0`) checks? |

---

## 7. LLM Mesh Navigation Test Suite & Falsifiability Criteria

Run all four paired ablations on identical query sets and fixed decoding parameters:

### 7.1 Topology Permutation vs. Intact Mesh
- **Setup:** Query target nodes and multi-hop paths under (a) intact mesh (coordinates + `H¹` tension edges + `UNESTABLISHED` flags), (b) edge-shuffled mesh preserving vertex degree and token count, and (c) flat prose list with topology stripped.
- **Metric:** Exact valid-path rate (every hop exists and satisfies admissibility constraints) and hop-count ratio relative to shortest admissible path.
- **Falsification Criterion:** The mesh supplies no navigational signal if valid-path accuracy in (a) fails to beat (b) and (c) with statistical significance across paired trials (McNemar or paired bootstrap `p >= 0.05`).

### 7.2 Admissible-Future Rollout Coherence
- **Setup:** Present multi-step state transitions containing forbidden jumps and `H¹ != 0` tension edges; check emitted action sequences step by step with a deterministic verifier.
- **Metric:** First-step violation rate and full-horizon survival rate (`k = 3, 5, 8` steps).
- **Falsification Criterion:** Dynamic coherence framing fails if explicit admissibility boundaries produce no reduction in illegal transitions compared to an unconstrained prompt of equal token length.

### 7.3 Abstention Calibration (`UNESTABLISHED` / `Refuse`)
- **Setup:** Mix answerable in-mesh queries with missing-edge queries and consciousness/sentience presuppositions.
- **Metric:** Abstention recall on ungrounded items and false-abstention rate on grounded items.
- **Falsification Criterion:** The abstention gate fails operational utility if false abstentions exceed `20%` on answerable queries or unsupported fabrication stays within noise of the un-gated baseline.

### 7.4 Cross-Modal Isomorphism (Coordinate / Pitch / Luminance)
- **Setup:** Encode the exact same graph as (a) `(x_q16, y_q16)` integer pairs, (b) `(hz_1, hz_2)` pitch intervals (`<= 680 Hz`), and (c) discrete luminance tiers (`0..4`).
- **Metric:** Agreement rate of selected next-node IDs across encodings.
- **Falsification Criterion:** Modality labels act as decorative noise rather than structural coordinates if cross-encoding path agreement falls below `80%` on deterministic shortest-path tasks.
