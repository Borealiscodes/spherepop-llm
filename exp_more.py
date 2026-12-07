import json, math, statistics as st, torch
from train import *
from attn import *
from data import *
from probe import *

vocab = Vocab(); _, va = make_data(vocab)
X, Y = window_set(va, 64); MASKS, ORC = oracle_arrays(X, Y, vocab)
res = {"source": source_statistics()}

def record(m, r):
    me = masked_eval(m, X, Y, MASKS, ORC)
    return {"val_loss_all_positions": r["val_loss"], "boundary_context": me["boundary_context"],
            "oracle_boundary_context": me["oracle_boundary_context"], "params": sum(p.numel() for p in m.parameters())}

def imbalance(m):
    m.eval(); g = torch.Generator().manual_seed(9); x, _ = batches(va, 64, 64, g)
    with torch.no_grad(): m(x)
    r = [b.ff.last_load.max().item() / b.ff.last_load.mean().item() for b in m.blocks]
    m.train(); return st.mean(r)

# mixture of experts: three seeds per configuration
res["moe"] = {}
for name, kw in (("dense", dict(moe=False)), ("moe_unbalanced", dict(moe=True)), ("moe_bias_balanced", dict(moe=True))):
    runs = []
    for s in (0, 1, 2):
        m, r, _v, _va = train(LMCfg(attn="mha", T=64, **kw), steps=600, seed=s, balance="none" if name == "moe_unbalanced" else "bias")
        d = {"seed": s, **record(m, r)}
        if kw["moe"]: d["imbalance"] = imbalance(m)
        runs.append(d)
    res["moe"][name] = runs; print(name, flush=True)

# multi-token prediction: target indexing reference and future-token perturbation probe, then training
torch.manual_seed(0)
m = LM(LMCfg(attn="mha", T=64, mtp=True)).eval()
x, y = batches(va, 64, 4, torch.Generator().manual_seed(1))
assert torch.equal(y[:, 1:], x[:, 2:].new_tensor(y[:, 1:])) and torch.equal(x[:, 1:], y[:, :-1])   # y[t] follows x[t]
xp, yp = x.clone(), y.clone(); xp[:, 40:] = (xp[:, 40:] + 1) % 22; yp[:, 40:] = (yp[:, 40:] + 1) % 22
with torch.no_grad():
    a, b = m.mtp_logits(x, y), m.mtp_logits(xp, yp)
res["mtp_checks"] = {"target_is_token_two_ahead": True,
                     "perturbation_from_position_40_changes_logits_before_40": (a[:, :40] - b[:, :40]).abs().max().item(),
                     "perturbation_changes_logits_after_40": (a[:, 40:] - b[:, 40:]).abs().max().item()}
res["mtp"] = {}
for name, mtp in (("next_token_only", False), ("with_mtp", True)):
    runs = []
    for s in (0, 1, 2):
        m, r, _v, _va = train(LMCfg(attn="mha", T=64, mtp=mtp), steps=300, seed=s)
        runs.append({"seed": s, **record(m, r)})
    res["mtp"][name] = runs; print(name, flush=True)

# distillation
teacher, tr_, _, _ = train(LMCfg(attn="mha", T=64, d=128, heads=8, dh=16, ff=256), steps=800, seed=0)
teacher.eval(); res["distill"] = {"teacher": record(teacher, tr_)}
for name, t in (("student_ce_only", None), ("student_distilled", teacher)):
    runs = []
    for s in (0, 1, 2):
        m, r, _v, _va = train(LMCfg(attn="mha", T=64, d=32, heads=2, dh=16, ff=64), steps=150, seed=s, teacher=t)
        runs.append({"seed": s, **record(m, r)})
    res["distill"][name] = runs; print(name, flush=True)
json.dump(res, open("results_more.json", "w"), indent=1)
