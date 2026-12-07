"""Attention variants (MHA, MQA, GQA, MLA with decoupled RoPE) with incremental decoding,
a feed-forward block with optional mixture of experts, and a small language model."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from program import _rope


@dataclass
class LMCfg:
    vocab: int = 32
    d: int = 64
    heads: int = 4
    dh: int = 16
    layers: int = 2
    ff: int = 128
    T: int = 64
    attn: str = "mha"      # mha | mqa | gqa | mla
    groups: int = 2        # gqa key/value heads
    d_c: int = 16          # mla latent width
    d_r: int = 8           # mla rotary key width
    moe: bool = False
    n_experts: int = 8
    n_shared: int = 1
    topk: int = 2
    mtp: bool = False      # multi-token prediction head (depth 2)


def causal_mask(T, S, device=None):
    return torch.ones(T, S, dtype=torch.bool, device=device).triu(S - T + 1)


class StdAttn(nn.Module):
    """MHA when n_kv = heads, MQA when n_kv = 1, GQA otherwise."""

    def __init__(self, c: LMCfg):
        super().__init__()
        self.c = c
        self.n_kv = {"mha": c.heads, "mqa": 1, "gqa": c.groups}[c.attn]
        self.q = nn.Linear(c.d, c.heads * c.dh, bias=False)
        self.k = nn.Linear(c.d, self.n_kv * c.dh, bias=False)
        self.v = nn.Linear(c.d, self.n_kv * c.dh, bias=False)
        self.o = nn.Linear(c.heads * c.dh, c.d, bias=False)

    def forward(self, x, cache=None, start=0):
        c, (B, T, _) = self.c, x.shape
        q = self.q(x).view(B, T, c.heads, c.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv, c.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv, c.dh).transpose(1, 2)
        q, k = _rope(q, offset=start), _rope(k, offset=start)
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        rep = c.heads // self.n_kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = q @ k.transpose(-1, -2) / math.sqrt(c.dh)
        s = s.masked_fill(causal_mask(T, k.shape[2], x.device), float("-inf"))
        a = torch.softmax(s, -1)
        return self.o((a @ v).transpose(1, 2).reshape(B, T, -1))


class MLAttn(nn.Module):
    """Multi-head latent attention. The cache holds the latent c_t and one rotary key k_t^R."""

    def __init__(self, c: LMCfg):
        super().__init__()
        self.c, self.absorb = c, False
        H, dh = c.heads, c.dh
        self.dkv = nn.Linear(c.d, c.d_c, bias=False)       # W^{DKV}
        self.uk = nn.Linear(c.d_c, H * dh, bias=False)     # W^{UK}
        self.uv = nn.Linear(c.d_c, H * dh, bias=False)     # W^{UV}
        self.qc = nn.Linear(c.d, H * dh, bias=False)       # content queries
        self.qr = nn.Linear(c.d, H * c.d_r, bias=False)    # rotary queries, per head
        self.kr = nn.Linear(c.d, c.d_r, bias=False)        # rotary key, shared by heads
        self.o = nn.Linear(H * dh, c.d, bias=False)

    def forward(self, x, cache=None, start=0):
        c, (B, T, _) = self.c, x.shape
        H, dh = c.heads, c.dh
        lat = self.dkv(x)                                              # (B,T,d_c)
        kr = _rope(self.kr(x).unsqueeze(1), offset=start)              # (B,1,T,d_r)
        if cache is not None:
            if "c" in cache:
                lat, kr = torch.cat([cache["c"], lat], 1), torch.cat([cache["kr"], kr], 2)
            cache["c"], cache["kr"] = lat, kr
        S = lat.shape[1]
        qc = self.qc(x).view(B, T, H, dh).transpose(1, 2)
        qr = _rope(self.qr(x).view(B, T, H, c.d_r).transpose(1, 2), offset=start)
        mask = causal_mask(T, S, x.device)
        scale = 1.0 / math.sqrt(dh + c.d_r)
        if not self.absorb:
            kc = self.uk(lat).view(B, S, H, dh).transpose(1, 2)
            v = self.uv(lat).view(B, S, H, dh).transpose(1, 2)
            s = (qc @ kc.transpose(-1, -2) + qr @ kr.transpose(-1, -2)) * scale
            a = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
            ctx = a @ v
        else:
            Wuk = self.uk.weight.view(H, dh, c.d_c)    # per head: (dh, d_c)
            Wuv = self.uv.weight.view(H, dh, c.d_c)
            qa = torch.einsum("bhtd,hdc->bhtc", qc, Wuk)              # query moved into latent space
            s = (qa @ lat.unsqueeze(1).transpose(-1, -2) + qr @ kr.transpose(-1, -2)) * scale
            a = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
            cl = a @ lat.unsqueeze(1)                                  # weights applied to latents first
            ctx = torch.einsum("bhtc,hdc->bhtd", cl, Wuv)
        return self.o(ctx.transpose(1, 2).reshape(B, T, -1))


class DenseFF(nn.Module):
    def __init__(self, c: LMCfg):
        super().__init__()
        self.up, self.down = nn.Linear(c.d, c.ff, bias=False), nn.Linear(c.ff, c.d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.up(x)))


class MoE(nn.Module):
    """Routed experts with optional shared experts and bias-based load balancing.

    The selection score is affinity + bias; the gate weight uses affinity alone, so the bias
    steers which experts are chosen without changing how chosen experts are weighted."""

    def __init__(self, c: LMCfg, balance: str = "bias"):
        super().__init__()
        self.c, self.balance = c, balance
        w = c.ff // c.topk
        self.experts = nn.ModuleList([DenseFFw(c.d, w) for _ in range(c.n_experts)])
        self.shared = nn.ModuleList([DenseFFw(c.d, w) for _ in range(c.n_shared)])
        self.router = nn.Linear(c.d, c.n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(c.n_experts))
        self.last_load = None

    def forward(self, x):
        c = self.c
        flat = x.reshape(-1, x.shape[-1])
        aff = torch.sigmoid(self.router(flat))                         # token-expert affinity
        sel = torch.topk(aff + self.bias, c.topk, dim=-1).indices      # selection uses the bias
        gate = torch.gather(aff, 1, sel)
        gate = gate / gate.sum(-1, keepdim=True)                       # weights do not
        out = sum(e(flat) for e in self.shared) if self.shared else torch.zeros_like(flat)
        for i, e in enumerate(self.experts):
            hit = (sel == i)
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel():
                g = (gate * hit).sum(-1)[rows].unsqueeze(-1)
                out = out.index_add(0, rows, g * e(flat[rows]))
        load = torch.bincount(sel.reshape(-1), minlength=c.n_experts).float()
        self.last_load = load
        if self.training and self.balance == "bias":
            with torch.no_grad():
                self.bias += 0.01 * torch.sign(load.mean() - load)
        return out.view_as(x)


class DenseFFw(nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.up, self.down = nn.Linear(d, w, bias=False), nn.Linear(w, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.up(x)))


class Block(nn.Module):
    def __init__(self, c: LMCfg, balance="bias"):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(c.d, eps=1e-6), nn.RMSNorm(c.d, eps=1e-6)
        self.attn = MLAttn(c) if c.attn == "mla" else StdAttn(c)
        self.ff = MoE(c, balance) if c.moe else DenseFF(c)

    def forward(self, x, cache=None, start=0):
        x = x + self.attn(self.n1(x), cache, start)
        return x + self.ff(self.n2(x))


class LM(nn.Module):
    def __init__(self, c: LMCfg, balance="bias"):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList([Block(c, balance) for _ in range(c.layers)])
        self.norm = nn.RMSNorm(c.d, eps=1e-6)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        if c.mtp:   # second head predicts the token two ahead from the hidden state and the next embedding
            self.mtp_proj = nn.Linear(2 * c.d, c.d, bias=False)
            self.mtp_block = Block(LMCfg(**{**c.__dict__, "moe": False, "attn": "mha"}))

    def forward(self, ids, caches=None, start=0, return_hidden=False):
        x = self.emb(ids)
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i], start)
        h = self.norm(x)
        lg = self.head(h)
        return (lg, h) if return_hidden else lg

    def mtp_logits(self, ids, tg):
        """Depth-two logits: the hidden state at t and the embedding of token t+1 give the
        distribution of token t+2. tg[:, t] is the token that follows ids[:, t]."""
        _lg, h = self(ids, return_hidden=True)
        z = self.mtp_block(self.mtp_proj(torch.cat([h[:, :-1], self.emb(tg[:, :-1])], -1)))
        return self.head(self.norm(z))

    def loss(self, ids, tg):
        lg = self(ids)
        L1 = F.cross_entropy(lg.reshape(-1, self.c.vocab), tg.reshape(-1))
        if not self.c.mtp:
            return L1, {"main": L1.item()}
        L2 = F.cross_entropy(self.mtp_logits(ids, tg).reshape(-1, self.c.vocab), tg[:, 1:].reshape(-1))
        return L1 + 0.3 * L2, {"main": L1.item(), "mtp": L2.item()}


def cache_bytes(caches):
    return sum(t.numel() * t.element_size() for c in caches for t in c.values())


def predicted_cache_bytes(c: LMCfg, B, S, p):
    if c.attn == "mla":
        return c.layers * B * S * (c.d_c + c.d_r) * p
    n_kv = {"mha": c.heads, "mqa": 1, "gqa": c.groups}[c.attn]
    return 2 * c.layers * B * S * n_kv * c.dh * p


@torch.no_grad()
def generate(model, prompt, n, use_cache=True):
    out = prompt.clone()
    if use_cache:
        caches = [dict() for _ in model.blocks]
        lg = model(out, caches, 0)
        for _ in range(n):
            nxt = lg[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, nxt], 1)
            lg = model(nxt, caches, out.shape[1] - 1)
        return out, caches
    for _ in range(n):
        nxt = model(out)[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], 1)
    return out, None
