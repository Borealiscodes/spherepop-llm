"""Exact source statistics, a window-protocol oracle, and a factorial agreement probe."""
import math, random
import torch
from data import ADJ, NOUN, VERB, INTR, batches


def sentences():
    """Every sentence of the grammar with its probability; the string includes the separator."""
    for sing in (True, False):
        for adj in ADJ:
            for n in NOUN:
                base = f"the {adj} {n[0] if sing else n[1]}"
                p0 = 0.5 * 0.2 * 0.2
                for iv in INTR:
                    yield f"{base} {iv[0 if sing else 1]} . ", p0 * 0.3 * 0.25
                for v in VERB:
                    for s2 in (True, False):
                        for n2 in NOUN:
                            for iv in INTR:
                                s = (f"{base} that {v[0] if sing else v[1]} the {n2[0] if s2 else n2[1]} "
                                     f"{iv[0 if sing else 1]} . ")
                                yield s, p0 * 0.7 / (4 * 2 * 5 * 4)


def source_statistics():
    S = list(sentences())
    assert abs(sum(p for _, p in S) - 1.0) < 1e-12
    mean_len = sum(p * len(s) for s, p in S)
    H = -sum(p * math.log(p) for _, p in S)
    return {"sentences": len(S), "mean_len": mean_len, "entropy_nats_per_sentence": H, "rate_nats_per_char": H / mean_len}


def _tables():
    pp, npp = {}, {}
    for s, p in sentences():
        for i in range(len(s)):
            pre = s[:i]
            pp[pre] = pp.get(pre, 0.0) + p
            npp[(pre, s[i])] = npp.get((pre, s[i]), 0.0) + p
    return pp, npp


_T = None


def oracle_nll(prefix, ch):
    """Bayes-optimal negative log-probability of ch given the text since the last sentence start."""
    global _T
    if _T is None:
        _T = _tables()
    pp, npp = _T
    return -math.log(npp[(prefix, ch)] / pp[prefix])


def window_set(va, T, B=64, n=8, seed=123):
    """The fixed validation windows, with the oracle loss and a mask of positions whose context
    contains a sentence boundary (so that the Bayes predictor is the sentence-level one)."""
    g = torch.Generator().manual_seed(seed)
    X, Y, M, O = [], [], [], []
    for _ in range(n):
        x, y = batches(va, T, B, g)
        X.append(x); Y.append(y)
    return X, Y


def oracle_arrays(X, Y, vocab):
    masks, orc = [], []
    for x, y in zip(X, Y):
        m = torch.zeros(x.shape, dtype=torch.bool); o = torch.zeros(x.shape)
        for b in range(x.shape[0]):
            s = vocab.dec(x[b]); tgt = vocab.dec(y[b]); last = None
            for t in range(x.shape[1]):
                if t >= 1 and s[t] == " " and s[t - 1] == ".":
                    last = t
                if last is not None:
                    m[b, t] = True; o[b, t] = oracle_nll(s[last + 1:t + 1], tgt[t])
        masks.append(m); orc.append(o)
    return masks, orc


@torch.no_grad()
def masked_eval(model, X, Y, masks, orc):
    model.eval(); allv, ctxv, orcv, cnt, tot = 0.0, 0.0, 0.0, 0, 0
    for x, y, m, o in zip(X, Y, masks, orc):
        nll = torch.nn.functional.cross_entropy(model(x).reshape(-1, model.c.vocab), y.reshape(-1), reduction="none").view_as(o)
        allv += nll.sum().item(); tot += nll.numel()
        ctxv += nll[m].sum().item(); orcv += o[m].sum().item(); cnt += m.sum().item()
    model.train()
    return {"all": allv / tot, "boundary_context": ctxv / cnt, "oracle_boundary_context": orcv / cnt, "fraction": cnt / tot}


# ------------------------------------------------------------ factorial agreement probe

def probe_items(rng, n):
    """Cells: head number, whether the clause noun matches it, whether the clause verb agrees with
    the head (agree) or conflicts with it (conflict, outside the training distribution), and a
    no-clause control."""
    cells = {}
    for sing in (True, False):
        for match in (True, False):
            for verb_agrees in (True, False):
                key = ("sing" if sing else "plur", "same" if match else "opposite", "grammatical" if verb_agrees else "conflict")
                items = []
                for _ in range(n):
                    n1, n2, v, iv = rng.choice(NOUN), rng.choice(NOUN), rng.choice(VERB), rng.choice(INTR)
                    clause_sing = sing if match else not sing
                    vsing = sing if verb_agrees else not sing
                    pre = f"the {rng.choice(ADJ)} {n1[0] if sing else n1[1]} that {v[0] if vsing else v[1]} the {n2[0] if clause_sing else n2[1]} "
                    items.append((pre, iv, sing))
                cells[key] = items
    for sing in (True, False):
        items = []
        for _ in range(n):
            n1, iv = rng.choice(NOUN), rng.choice(INTR)
            items.append((f"the {rng.choice(ADJ)} {n1[0] if sing else n1[1]} ", iv, sing))
        cells[("sing" if sing else "plur", "none", "no-clause")] = items
    return cells


@torch.no_grad()
def preference(model, vocab, pre, iv, sing):
    """Does the model prefer the complete correct continuation (verb form and period) to the
    complete incorrect one? Whole continuations are compared, so this is a candidate-continuation
    preference and not a pure grammatical decision."""
    scores = []
    for form in (iv[0 if sing else 1], iv[1 if sing else 0]):
        ids = vocab.enc(pre + form + " .").unsqueeze(0)
        lp = torch.log_softmax(model(ids[:, :-1]), -1)
        k = len(pre) - 1
        scores.append(lp[0, torch.arange(k, ids.shape[1] - 1), ids[0, k + 1:]].sum().item())
    return scores[0] > scores[1]


def run_probe(model, vocab, n=100, seed=7):
    model.eval(); out = {}
    for key, items in probe_items(random.Random(seed), n).items():
        out["/".join(key)] = sum(preference(model, vocab, *it) for it in items) / n
    model.train(); return out
