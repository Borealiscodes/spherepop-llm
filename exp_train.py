import json, statistics as st, torch
from train import *
from attn import *
from probe import *

vocab = Vocab(); _, va = make_data(vocab)
X, Y = window_set(va, 64); MASKS, ORC = oracle_arrays(X, Y, vocab)
out = {"source": source_statistics(), "variants": {}}
SEEDS = [0, 1, 2, 3, 4]
for kind in ("mha", "mqa", "gqa", "mla"):
    runs = []
    for s in SEEDS:
        c = LMCfg(attn=kind, T=64, d_c=16, d_r=8)
        m, r, _v, _va = train(c, steps=800, seed=s)
        me = masked_eval(m, X, Y, MASKS, ORC)
        runs.append({"seed": s, "val_loss_all_positions": r["val_loss"], **me, "params": sum(p.numel() for p in m.parameters()),
                     "probe": run_probe(m, vocab)})
    out["variants"][kind] = {"cache_bytes_per_token_fp32": predicted_cache_bytes(LMCfg(attn=kind), 1, 1, 4), "runs": runs}
    print(kind, st.mean(r["boundary_context"] for r in runs), flush=True)
json.dump(out, open("results_attn.json", "w"), indent=1)
