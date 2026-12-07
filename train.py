import math, time, torch
from attn import LM, LMCfg
from data import Vocab, corpus, batches


def make_data(vocab):
    tr = vocab.enc(corpus(300000, 1)); va = vocab.enc(corpus(40000, 2))
    return tr, va


@torch.no_grad()
def evaluate(model, va, T, B=64, n=8):
    model.eval(); g = torch.Generator().manual_seed(123); tot = 0.0
    for _ in range(n):
        x, y = batches(va, T, B, g)
        lg = model(x)
        tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)).item()
    model.train(); return tot / n


def train(cfg: LMCfg, steps=600, seed=0, B=32, lr=3e-3, balance="bias", log=None, teacher=None):
    torch.manual_seed(seed)
    vocab = Vocab(); cfg.vocab = len(vocab.chars); tr, va = make_data(vocab)
    m = LM(cfg, balance); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed + 100); t0 = time.time()
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for s in range(steps):
        x, y = batches(tr, cfg.T, B, g)
        if teacher is None:
            L, parts = m.loss(x, y)
        else:   # distillation: match the teacher's distribution and the data
            with torch.no_grad(): tl = teacher(x)
            sl = m(x)
            kl = torch.nn.functional.kl_div(sl.log_softmax(-1).reshape(-1, sl.shape[-1]),
                                            tl.log_softmax(-1).reshape(-1, sl.shape[-1]), log_target=True, reduction="batchmean")
            L = 0.5 * kl + 0.5 * torch.nn.functional.cross_entropy(sl.reshape(-1, sl.shape[-1]), y.reshape(-1)); parts = {}
        opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if log is not None and s % 50 == 0: log(s, L.item(), m)
    v = evaluate(m, va, cfg.T)
    return m, {"val_loss": v, "val_ppl": math.exp(v), "seconds": time.time() - t0}, vocab, va
