"""Negative control: a program that omits the causal Refuse must disagree with the direct model."""
import torch
from program import Executor
from models import *
torch.manual_seed(0)
cfg = Cfg(); P = init_gpt(cfg)
ids = torch.randint(0, cfg.vocab, (4, cfg.T)); tg = torch.randint(0, cfg.vocab, (4, cfg.T))
good = gpt_program(cfg); bad = gpt_program(cfg); bad.refusals.clear()
vg, _ = Executor(good).run({"ids": ids, "targets": tg, **P}); vb, _ = Executor(bad).run({"ids": ids, "targets": tg, **P})
ld, _ = gpt_direct(P, ids, tg, cfg)
print("good", (vg["loss"] - ld).abs().item(), "unmasked", (vb["loss"] - ld).abs().item(), "genesis differ", good.genesis() != bad.genesis())
# causality probe: perturb the last token and see whether earlier logits move
ids2 = ids.clone(); ids2[:, -1] = (ids2[:, -1] + 1) % cfg.vocab
for nm, pr in (("with Refuse", good), ("without", bad)):
    a, _ = Executor(pr).run({"ids": ids, "targets": tg, **P}); b, _ = Executor(pr).run({"ids": ids2, "targets": tg, **P})
    print(nm, "earlier-position change", (a["logits"][:, :-1] - b["logits"][:, :-1]).abs().max().item())
