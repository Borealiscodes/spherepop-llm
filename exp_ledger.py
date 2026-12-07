import json, torch
from program import Executor
from models import *
from ledger import *
torch.manual_seed(0)
cfg = Cfg(); P = init_tiny(cfg); prog = tiny_program(); ex = Executor(prog); led = Ledger(prog.genesis())
g = torch.Generator().manual_seed(3)
for s in range(20):
    ids = torch.randint(0, cfg.vocab, (8, 16), generator=g); tg = (ids * 3 + 1) % cfg.vocab     # a learnable map
    vb = tensor_digest(P); vals, w = ex.run({"ids": ids, "targets": tg, **P})
    gr = torch.autograd.grad(vals["loss"], list(P.values()))
    with torch.no_grad():
        for (k, q), gg in zip(P.items(), gr): q -= 1.0 * gg
    led.append(s, vb, w.digest(), vals["loss"].item(), tensor_digest(P))
save_checkpoint("/tmp/ck.pt", P, led, prog.genesis())
r1 = verify_checkpoint("/tmp/ck.pt")
ck = torch.load("/tmp/ck.pt"); ck["entries"][7]["loss"] = "0.0"; torch.save(ck, "/tmp/ck_bad.pt"); r2 = verify_checkpoint("/tmp/ck_bad.pt")
ck = torch.load("/tmp/ck.pt"); ck["params"]["W"] = ck["params"]["W"] + 1e-9; torch.save(ck, "/tmp/ck_bad2.pt"); r3 = verify_checkpoint("/tmp/ck_bad2.pt")
print(json.dumps({"loss_first": float(led.entries[0]["loss"]), "loss_last": float(led.entries[-1]["loss"]),
  "intact": r1, "edited_entry": r2, "edited_parameters": r3, "entries": len(led.entries)}, indent=1))
