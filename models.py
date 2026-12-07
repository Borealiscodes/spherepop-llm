"""Model definitions: direct PyTorch references and the same models as SpherePOP programs."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from program import Program, _rope, _rmsnorm


@dataclass
class Cfg:
    vocab: int = 32
    d: int = 32
    heads: int = 4
    layers: int = 2
    ff: int = 64
    T: int = 32
    kv: int = 0          # key-value heads; 0 means one per head (multi-head attention)


# ------------------------------------------------------------ tiny next-token model

def init_tiny(cfg: Cfg, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g, dtype=dtype) * 0.1).requires_grad_()
    return {"E": r(cfg.vocab, cfg.d), "W": r(cfg.d, cfg.vocab)}


def tiny_direct(params, ids, targets):
    logits = params["E"][ids] @ params["W"]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)), logits


def tiny_program():
    p = Program()
    for n in ("ids", "targets", "E", "W"):
        p.external(n)
    h = p.apply("embed", "E", "ids", name="h")
    lg = p.apply("matmul", h, "W", name="logits")
    p.apply("cross_entropy", lg, "targets", name="loss")
    return p


# ------------------------------------------------------------ causal transformer

def kv_heads(cfg: Cfg) -> int:
    return cfg.kv or cfg.heads


def init_gpt(cfg: Cfg, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    dkv = kv_heads(cfg) * (cfg.d // cfg.heads)
    r = lambda *s, sc=0.1: (torch.randn(*s, generator=g, dtype=dtype) * sc).requires_grad_()
    one = lambda *s: torch.ones(*s, dtype=dtype).requires_grad_()
    P = {"E": r(cfg.vocab, cfg.d)}
    for l in range(cfg.layers):
        P[f"g1_{l}"] = one(cfg.d)
        P[f"Wq_{l}"] = r(cfg.d, cfg.d)
        P[f"Wk_{l}"] = r(cfg.d, dkv)
        P[f"Wv_{l}"] = r(cfg.d, dkv)
        P[f"Wo_{l}"] = r(cfg.d, cfg.d)
        P[f"g2_{l}"] = one(cfg.d)
        P[f"W1_{l}"] = r(cfg.d, cfg.ff)
        P[f"W2_{l}"] = r(cfg.ff, cfg.d)
    P["gf"] = one(cfg.d)
    P["Wout"] = r(cfg.d, cfg.vocab)
    return P


def gpt_direct(P, ids, targets, cfg: Cfg):
    x = P["E"][ids]
    B, T, d = x.shape
    H, dh = cfg.heads, d // cfg.heads
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    for l in range(cfg.layers):
        h = _rmsnorm(x, P[f"g1_{l}"])
        q, k, v = (h @ P[f"{n}_{l}"] for n in ("Wq", "Wk", "Wv"))
        sp = lambda t, n: t.view(B, T, n, dh).transpose(1, 2)
        G = kv_heads(cfg)
        q, k, v = _rope(sp(q, H)), _rope(sp(k, G)), sp(v, G)
        k, v = k.repeat_interleave(H // G, dim=1), v.repeat_interleave(H // G, dim=1)
        s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(dh))
        a = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
        o = (a @ v).transpose(1, 2).reshape(B, T, d)
        x = x + o @ P[f"Wo_{l}"]
        h = _rmsnorm(x, P[f"g2_{l}"])
        x = x + F.silu(h @ P[f"W1_{l}"]) @ P[f"W2_{l}"]
    logits = _rmsnorm(x, P["gf"]) @ P["Wout"]
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab), targets.reshape(-1))
    return loss, logits


def gpt_program(cfg: Cfg):
    p = Program()
    p.external("ids"); p.external("targets"); p.external("E")
    names = ["gf", "Wout"]
    for l in range(cfg.layers):
        names += [f"g1_{l}", f"Wq_{l}", f"Wk_{l}", f"Wv_{l}", f"Wo_{l}", f"g2_{l}", f"W1_{l}", f"W2_{l}"]
    for n in names:
        p.external(n)
    H, dh = cfg.heads, cfg.d // cfg.heads
    x = p.apply("embed", "E", "ids", name="x0")
    for l in range(cfg.layers):
        s = f"L{l}."
        h = p.apply("rmsnorm", x, f"g1_{l}", name=s + "norm1")
        q = p.apply("matmul", h, f"Wq_{l}", name=s + "q")
        k = p.apply("matmul", h, f"Wk_{l}", name=s + "k")
        v = p.apply("matmul", h, f"Wv_{l}", name=s + "v")
        q = p.apply("split_heads", q, h=H, name=s + "qh")
        k = p.apply("split_heads", k, h=kv_heads(cfg), name=s + "kh")
        v = p.apply("split_heads", v, h=kv_heads(cfg), name=s + "vh")
        q = p.apply("rope", q, name=s + "qr")
        k = p.apply("rope", k, name=s + "kr")
        if kv_heads(cfg) != H:
            k = p.apply("repeat_heads", k, r=H // kv_heads(cfg), name=s + "krep")
            v = p.apply("repeat_heads", v, r=H // kv_heads(cfg), name=s + "vrep")
        kt = p.apply("swap", k, name=s + "kT")
        sc = p.apply("bmm", q, kt, name=s + "scores_raw")
        sc = p.apply("scale", sc, c=1.0 / math.sqrt(dh), name=s + "scores")
        a = p.apply("softmax_masked", sc, name=s + "attn")
        p.refuse(a, "causal")
        o = p.apply("bmm", a, v, name=s + "ctx")
        o = p.apply("merge_heads", o, name=s + "merged")
        o = p.apply("matmul", o, f"Wo_{l}", name=s + "proj")
        x = p.apply("add", x, o, name=s + "res1")
        h = p.apply("rmsnorm", x, f"g2_{l}", name=s + "norm2")
        u = p.apply("matmul", h, f"W1_{l}", name=s + "up")
        u = p.apply("silu", u, name=s + "act")
        u = p.apply("matmul", u, f"W2_{l}", name=s + "down")
        x = p.apply("add", x, u, name=s + "res2")
    x = p.apply("rmsnorm", x, "gf", name="normf")
    lg = p.apply("matmul", x, "Wout", name="logits")
    p.apply("cross_entropy", lg, "targets", name="loss")
    return p
