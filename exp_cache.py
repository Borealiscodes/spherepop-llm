import json, time, torch
from attn import *

torch.manual_seed(0)
res = {}
for kind in ("mha", "mqa", "gqa", "mla"):
    torch.manual_seed(1)
    c = LMCfg(attn=kind, vocab=40, T=96); m = LM(c).double().eval()
    prompt = torch.randint(0, 40, (2, 16))
    g1, caches = generate(m, prompt, 48, True)
    g0, _ = generate(m, prompt, 48, False)
    # logits agreement for the final position
    with torch.no_grad():
        full = m(g1)[:, -1]
        cc = [dict() for _ in m.blocks]; m(g1[:, :-1], cc, 0); inc = m(g1[:, -1:], cc, g1.shape[1] - 1)[:, -1]
    r = {"tokens_equal": bool(torch.equal(g1, g0)), "logit_maxdiff": (full - inc).abs().max().item(),
         "cache_bytes": cache_bytes(caches), "predicted": predicted_cache_bytes(c, 2, 64, 8),
         "params": sum(p.numel() for p in m.parameters())}
    if kind == "mla":
        m.blocks[0].attn.absorb = True; m.blocks[1].attn.absorb = True
        ga, _ = generate(m, prompt, 48, True)
        with torch.no_grad():
            cc = [dict() for _ in m.blocks]; m(g1[:, :-1], cc, 0); inc2 = m(g1[:, -1:], cc, g1.shape[1] - 1)[:, -1]
        r["absorbed_tokens_equal"] = bool(torch.equal(ga, g1)); r["absorbed_logit_maxdiff"] = (inc - inc2).abs().max().item()
    res[kind] = r
print(json.dumps(res, indent=1))
