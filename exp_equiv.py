"""Program versus direct PyTorch, history verification, and kernel conformance checks.
Decisive conditions are asserted; raw measurements are printed."""
import json, torch
import kernel as K
from program import Executor, DataflowError
import program as PG
from models import *
import attn as A

def maxdiff(a, b): return (a - b).abs().max().item()

def build(kind, cfg):
    if kind == "tiny":
        return init_tiny(cfg), tiny_program(), (lambda P, i, t: tiny_direct(P, i, t))
    return init_gpt(cfg), gpt_program(cfg), (lambda P, i, t: gpt_direct(P, i, t, cfg))

def check(kind, cfg):
    torch.manual_seed(0)
    P, prog, direct = build(kind, cfg)
    ids = torch.randint(0, cfg.vocab, (4, cfg.T)); tg = torch.randint(0, cfg.vocab, (4, cfg.T))
    ex = Executor(prog)
    vals, w = ex.run({"ids": ids, "targets": tg, **P})
    loss_d, logits_d = direct(P, ids, tg)
    out = {"nodes": len(prog.order), "events": len(w.history),
           "loss_diff": maxdiff(vals["loss"], loss_d), "logit_diff": maxdiff(vals["logits"], logits_d),
           "conserved": w.possibility() == len(w.omega0), "omega_final": len(w.state.option_space)}
    gp = torch.autograd.grad(vals["loss"], list(P.values()), retain_graph=True)
    gd = torch.autograd.grad(loss_d, list(P.values()))
    out["grad_diff"] = max(maxdiff(a, b) for a, b in zip(gp, gd))
    Pa = {k: v.detach().clone().requires_grad_() for k, v in P.items()}
    Pb = {k: v.detach().clone().requires_grad_() for k, v in P.items()}
    for _ in range(5):
        for Q, mode in ((Pa, "p"), (Pb, "d")):
            L = ex.run({"ids": ids, "targets": tg, **Q})[0]["loss"] if mode == "p" else direct(Q, ids, tg)[0]
            g = torch.autograd.grad(L, list(Q.values()))
            with torch.no_grad():
                for (k, q), gg in zip(Q.items(), g): q -= 0.5 * gg
    out["update_diff"] = max(maxdiff(Pa[k], Pb[k]) for k in P)
    vals2, w2 = ex.replay(w.history, {"ids": ids, "targets": tg, **P})
    out["replay_digest_equal"] = w.digest() == w2.digest()
    out["replay_bitwise_equal"] = bool(torch.equal(vals["loss"], vals2["loss"]))
    for k in ("loss_diff", "logit_diff", "grad_diff", "update_diff"): assert out[k] == 0.0, (kind, k, out[k])
    assert out["conserved"] and out["omega_final"] == 0 and out["replay_digest_equal"] and out["replay_bitwise_equal"]
    return out, (P, prog, ex, w, ids, tg)

def generation(cfg, n=10):
    """Greedy generation through the program and through the direct model must agree."""
    P, prog, direct = build("gpt", cfg); ex = Executor(prog)
    seq_p = seq_d = torch.randint(0, cfg.vocab, (2, 6))
    for _ in range(n):
        for which in ("p", "d"):
            s = seq_p if which == "p" else seq_d
            tg = s.clone()
            lg = ex.run({"ids": s, "targets": tg, **P})[0]["logits"] if which == "p" else direct(P, s, tg)[1]
            nxt = lg[:, -1].argmax(-1, keepdim=True)
            if which == "p": seq_p = torch.cat([seq_p, nxt], 1)
            else: seq_d = torch.cat([seq_d, nxt], 1)
    assert torch.equal(seq_p, seq_d)
    return {"generated_tokens": n, "equal": True}

def tamper(prog, ex, hist, bindings):
    H = list(hist); res = {}
    def attempt(name, h, complete=True):
        try: ex.replay(h, bindings, complete); res[name] = "accepted"
        except (DataflowError, K.ArbiterError, KeyError) as e: res[name] = type(e).__name__
    i = next(i for i, e in enumerate(H) if e.kind == K.Kind.BIND)
    b = H[i]; other = next(x for x in prog.externals if x != b.b and x not in ("ids", "targets"))
    attempt("changed_operand", H[:i] + [K.Bind(b.a, other, b.tag)] + H[i + 1:])
    j = next(i for i, e in enumerate(H) if e.kind == K.Kind.COLLAPSE)
    attempt("removed_observation", H[:j] + H[j + 1:])
    attempt("truncated_history", H[:-3])
    attempt("unknown_event_kind", H + [K.Event(99, "z")])
    p = next(i for i, e in enumerate(H) if e.kind == K.Kind.POP)
    attempt("pop_before_bind", H[:p - 1] + [H[p]] + H[p - 1:p] + H[p + 1:])
    attempt("undeclared_refusal", [K.Refuse(prog.order[0], "invented")] + H)
    attempt("duplicate_observation", H[:j + 1] + [H[j]] + H[j + 1:])
    for k, v in res.items(): assert v != "accepted", k
    return res

def mapped_module(cfg, P, ids):
    """The nn.Module transformer with parameters copied from the program's dictionary."""
    c = A.LMCfg(vocab=cfg.vocab, d=cfg.d, heads=cfg.heads, dh=cfg.d // cfg.heads, layers=cfg.layers,
                ff=cfg.ff, T=cfg.T, attn="mha")
    m = A.LM(c).double()
    with torch.no_grad():
        m.emb.weight.copy_(P["E"]); m.norm.weight.copy_(P["gf"]); m.head.weight.copy_(P["Wout"].T)
        for l, b in enumerate(m.blocks):
            b.n1.weight.copy_(P[f"g1_{l}"]); b.n2.weight.copy_(P[f"g2_{l}"])
            for nm, key in (("q", "Wq"), ("k", "Wk"), ("v", "Wv"), ("o", "Wo")):
                getattr(b.attn, nm).weight.copy_(P[f"{key}_{l}"].T)
            b.ff.up.weight.copy_(P[f"W1_{l}"].T); b.ff.down.weight.copy_(P[f"W2_{l}"].T)
        lg = m(ids)
    return lg

if __name__ == "__main__":
    out = {}
    base = Cfg()
    out["tiny"], _ = check("tiny", base)
    out["gpt_mha"], (P, prog, ex, w, ids, tg) = check("gpt", base)
    out["gpt_gqa2"], _ = check("gpt", Cfg(kv=2))
    out["gpt_mqa"], _ = check("gpt", Cfg(kv=1))
    out["generation"] = generation(base)
    out["tamper_gpt"] = tamper(prog, ex, w.history, {"ids": ids, "targets": tg, **P})
    Pt, progt, ext, wt, idt, tgt = check("tiny", base)[1]
    out["tamper_tiny"] = tamper(progt, ext, wt.history, {"ids": idt, "targets": tgt, **Pt})
    lg_m = mapped_module(base, P, ids); lg_p = ex.run({"ids": ids, "targets": tg, **P})[0]["logits"]
    out["module_versus_program_logit_diff"] = maxdiff(lg_m, lg_p); assert out["module_versus_program_logit_diff"] < 1e-12
    # kernel conformance and atomicity
    c = K.World({"1", "2", "3"}, {"identity"})
    c.propose([K.Pop("1"), K.Bind("1", "2", "adjacent"), K.Collapse("identity")])
    out["sphist1_fixture_09"] = {"bytes": len(c.envelope()), "digest": c.digest(), "matches": c.digest() == "bf4988c6e7a3c379"}
    assert out["sphist1_fixture_09"]["matches"]
    n = len(c.history)
    try: c.propose([K.Pop("2"), K.Pop("2")]); atomic = False
    except K.ArbiterError: atomic = len(c.history) == n and "2" in c.state.option_space
    out["atomic_rejection"] = atomic; assert atomic
    bad = {}
    for nm, ev in (("unknown_kind", K.Event(99, "z")), ("bind_missing_operand", K.Event(K.Kind.BIND, "a", None)),
                   ("uncertified_rule", K.Collapse("mystery")), ("refuse_no_reason", K.Refuse("1", ""))):
        try: c.submit(ev); bad[nm] = "accepted"
        except K.ArbiterError as e: bad[nm] = type(e).__name__
        assert bad[nm] != "accepted"
    out["kernel_rejections"] = bad
    print(json.dumps(out, indent=1))
