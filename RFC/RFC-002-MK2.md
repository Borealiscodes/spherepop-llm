# RFC-002 Mk2: Deterministic Input Dispatch (AutoHotkey vs. Neural Routing), Phase 4 Accessible Switchboards, and Unblinding the Billiards Toy

- **Identifier:** `RFC-002-MK2`
- **Status:** Draft — Progressive Unblinding (`admissible-billiards` Playable Modes Guide unblinded)
- **Date:** 2026-12-18
- **Audited References:**
  - `Borealiscodes/admissible-billiards` (*Playable Modes Guide* pasted inline; unblinded for this revision)
  - `standardgalactic/example` (*Autohotkey Examples* — `AutoCorrect.ahk`, `HotkeyParser.ahk`, `Hotstring Helper.ahk`, `Swap Key Value.ahk`, `Vim Navigation Basics.txt`, `Class_SQLiteDB.ahk`, `Clipjump.ahk`)
- **License:** `GPL-3.0-or-later`

---

## 1. Summary

This RFC addresses three questions across Phases 1–4 of the `switchboard-bench` roadmap:

1. Compatibility between Phases 1–3 and AutoHotkey-style key/hotstring dispatch, separating deterministic human macro expansion from probabilistic neural routing.
2. Whether accessible, understandable switchboards belong in Phase 4 as read-only Ledger 2 projections rather than inside Ledger 1 kernels or model weights.
3. What unblinding `admissible-billiards` (*Playable Modes Guide*) actually contributes to Phases 1–4—and where importing it would hinder or duplicate existing work.

---

## 2. AutoHotkey in Human Use vs. Neural Networks (Phases 1–3)

In `standardgalactic/example`, the core scripting files (`HotkeyParser.ahk`, `AutoCorrect.ahk`, `Hotstring Helper.ahk`, `Swap Key Value.ahk`, `Vim Navigation Basics.txt`, `Class_SQLiteDB.ahk`) implement deterministic, user-authored trigger-to-action tables on Windows (`key chord / typed prefix -> exact replacement or window switch`).

| Property | Human AutoHotkey Dispatch | Neural Network Token / Action Routing |
| :--- | :--- | :--- |
| **Rule Source** | Explicitly written by the user (`trigger -> action`) | Learned statistical weights over token sequences |
| **Execution Guarantee** | Exact match fires the bound command; unmatched input passes through unchanged | Softmax probability distribution across the vocabulary unless masked at decode time |
| **Failure Mode** | Trigger collision or stale window context (caught immediately by inspecting the table) | Confident out-of-set emission, paraphrase drift, and silent skipping of missing premises |
| **Platform Scope** | Windows-only runtime (`.ahk` / `.exe`); not directly runnable on Linux/ARM64 Termux | Cross-platform weights, subject to float rounding unless constrained to integer kernels |

### Phase 1–3 Compatibility Contract

Do not run AutoHotkey scripts inside Phase 1–3 benchmarks or CI runners. Instead, treat AutoHotkey as an **external Ledger 2 client** speaking the same plain JSON/line switchboard contract (`trigger_id -> candidate_id | UNESTABLISHED`):

- **Phase 1 (`src/bm25f_rrf.py` + `src/abstention_gate.py`):** Accepts normalized UTF-8 query strings and returns a single candidate ID (or `UNESTABLISHED`). Any OS hotkey layer (AutoHotkey on Windows, shell/keybindings on Linux/Termux) simply sends a string and receives an ID.
- **Phase 2 (`crates/ternary_oracle` + `frame_codec`):** Operates on fixed binary frames (`<= 1450 B`) and integer bit-planes (`FP_OPS = 0`). Keep `.ahk` scripts outside this layer.
- **Phase 3 (Workstation `synapse` boundary):** Hotkeys may invoke read-only span lookup on sensitive corpora, never bypass `abstention_gate.py`, and never auto-paste model-generated prose into primary source files.

---

## 3. Phase 4: Accessible, Understandable Switchboards

Accessible, human-readable switchboards belong in **Phase 4** as strictly read-only **Ledger 2** views over locked Phase 1–3 outputs. Placing accessibility formatting inside Ledger 2 ensures that screen-reader text, keyboard navigation, and audio cues can evolve freely without mutating state transitions, budgets, or `SHA-256` receipts.

The unblinded `admissible-billiards` guide (`views/accessible-readout.mjs`) provides a concrete template worth adopting verbatim for Phase 4:

- Polite live-region updates (`role="status"` rather than assertive interruption)
- Bounded sine audio (`<= 850 Hz` in `admissible-billiards`; tighten to the strictest ecosystem cap of `<= 680 Hz` when composed with `sutra-abacus` and `zen-acoustic-thoughtboard`)
- Hard motion invariants: `strobeAllowed: false` and `cameraShakeAllowed: false`
- Compact 5-cell Unicode Braille progress/state bars (`U+2800`–`U+28FF`)
- Full keyboard navigation mirroring discrete switchboard slots (consistent with `Vim Navigation Basics` modal keys without requiring pointer precision)

---

## 4. Unblinding Audit: `admissible-billiards` (Helps vs. Hinders)

### 4.1 What Helps (Adopt Into Phases 1 & 4)

1. **Non-Commuting Order-Conflict Check (`core/dual-cue.mjs`):** Testing `[A, B] = AB - BA != 0` in exact `BigInt` `Q16.16` arithmetic (`65,536` scale) and emitting `Refuse(reason=NON_COMMUTING_ORDER_CONFLICT)` while preserving both `branchAB` and `branchBA` is directly useful in **Phase 1** whenever two retrieval/routing rules fire simultaneously and rule order changes the selected node ID.
2. **Explicit Step Budgets (`BUDGET_EXCEEDED`):** Halting cleanly on tick `6` under `budget: 5` with `Refuse(reason=BUDGET_EXCEEDED, budgetRemaining=0)` provides a deterministic loop guard for multi-hop graph navigation tests.
3. **Quarantining Non-Confluent Sandboxes (`sandbox/unsettled-scope.mjs`):** Keeping racing rules (`INNER_FIRST -> 2` vs. `BOUNDARY_FIRST -> 1`, `confluent: false`) explicitly marked `authoritativeLedger1: false` outside `SHA-256` receipts is clean engineering hygiene for experimental prompt/rule tests.
4. **Read-Only Accessible Readout (`views/accessible-readout.mjs`):** Supplies the Phase 4 Ledger 2 contract directly without touching Phase 1–2 kernels.

### 4.2 What Hinders or Duplicates (Keep Outside `switchboard-bench`)

1. **Sturmian / Rote Crossing Sequences (`core/parity-shot.mjs`, `core/curved-shot.mjs`):** Floor-crossing parity sequences for `k * sqrt(2)` and `k^2 * sqrt(2)` are self-contained dynamical-systems teaching demos. They do not test LLM switchboard routing, translation seams, or citation recall, and should remain inside `admissible-billiards`.
2. **Small Hardcoded 3-Room Sheaf Loop (`core/sheaf-loop.mjs`):** Checking `restrictTo * x_to - restrictFrom * x_from = 0` over three hand-picked scalar values (`A=1, B=2, C=1`) repeats the same caveat noted in `RFC-001-ADDENDUM-A`: unless restriction maps are derived from real schema keys or model parameters rather than chosen by hand to cancel out, zero residual verifies arithmetic setup rather than corpus consistency.
3. **Binary Media Bloat Pattern (`standardgalactic/example`):** Note for Phase 4 packaging that `standardgalactic/example` stores `.exe`, `.chm`, `.pdf`, `.ttf`, `.gif`, `.jpg`, and `.mhtml` duplicates in Git root—the exact bloat pattern barred by `switchboard-bench`'s `< 100 KB` source-only policy.

---

## 5. Phase 4 Falsifiability Check (Accessible Switchboard Parity)

- **Setup:** Present `40` routing states (including `BUDGET_EXCEEDED`, `NON_COMMUTING_ORDER_CONFLICT`, and `UNESTABLISHED`) via (a) raw JSON trace and (b) the Phase 4 Ledger 2 accessible readout (`role="status"` text + 5-cell Braille bar + `<= 680 Hz` tone tag).
- **Invariants Verified Automatically:**
  1. `receiptSha256` before and after attaching any Phase 4 view is byte-identical.
  2. Zero frames set `strobeAllowed: true`, `cameraShakeAllowed: true`, or audio frequency `> 680 Hz`.
  3. Keyboard-only navigation reaches every candidate slot and the `UNESTABLISHED` action in `<= N + 1` keypresses for `N` candidates.
- **Falsification Criterion:** Fail Phase 4 if attaching or toggling any accessible readout alters a single Ledger 1 routing output, drops an explicit refusal reason (`BUDGET_EXCEEDED`, `NON_COMMUTING_ORDER_CONFLICT`, `UNESTABLISHED`), or exceeds the `680 Hz` acoustic ceiling.
