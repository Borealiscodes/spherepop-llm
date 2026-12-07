"""Programs: declared computations whose construction is recorded as SpherePOP events,
a dataflow verifier that checks a history against the declaration, and an executor that
maps observations to PyTorch operations."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import kernel as K

RULE_PREFIX = "torch:"


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    args: tuple
    attrs: tuple  # sorted (key, value) pairs, JSON serialisable


class Program:
    """A finite declaration of nodes (the option space) over external names."""

    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.order: list[str] = []
        self.externals: list[str] = []
        self.refusals: list[tuple] = []
        self._n = 0

    def external(self, name: str) -> str:
        if name in self.externals or name in self.nodes:
            raise ValueError(f"duplicate name {name}")
        self.externals.append(name)
        return name

    def apply(self, op: str, *args: str, name: str | None = None, **attrs) -> str:
        for a in args:
            if a not in self.nodes and a not in self.externals:
                raise KeyError(f"unknown operand {a}")
        self._n += 1
        name = name or f"n{self._n}_{op}"
        if name in self.nodes or name in self.externals:
            raise ValueError(f"duplicate name {name}")
        self.nodes[name] = Node(name, op, tuple(args), tuple(sorted(attrs.items())))
        self.order.append(name)
        return name

    def refuse(self, node: str, reason: str) -> None:
        self.refusals.append((node, reason))

    def genesis(self) -> str:
        """Digest of the full declaration: operators and attributes are not in the history."""
        h = hashlib.sha256()
        h.update(json.dumps(self.externals).encode())
        for n in self.order:
            nd = self.nodes[n]
            h.update(json.dumps([nd.name, nd.op, nd.args, nd.attrs], default=str).encode())
        h.update(json.dumps(self.refusals).encode())
        return h.hexdigest()

    def certified_rules(self) -> set:
        """One observation rule per node: what may be observed is fixed with the world."""
        return {RULE_PREFIX + n for n in self.order}

    def construction_history(self) -> list:
        ev = []
        for node, reason in self.refusals:
            ev.append(K.Refuse(node, reason))
        for n in self.order:
            nd = self.nodes[n]
            for i, a in enumerate(nd.args):
                ev.append(K.Bind(n, a, str(i)))
            ev.append(K.Pop(n))
            ev.append(K.Collapse(RULE_PREFIX + n))
        return ev

    def new_world(self) -> K.World:
        return K.World(set(self.order), self.certified_rules())


class DataflowError(Exception):
    pass


class UnknownObject(DataflowError):
    pass


class BindingMismatch(DataflowError):
    pass


class OperandNotCommitted(DataflowError):
    pass


class NotCommitted(DataflowError):
    pass


class MissingObservation(DataflowError):
    pass


class DuplicateObservation(DataflowError):
    pass


class RefusalMismatch(DataflowError):
    pass


class Incomplete(DataflowError):
    pass


class Verifier:
    """Application policy, separate from the base arbiter: checks that each event of a
    history agrees with the program declaration before any arithmetic is run."""

    def __init__(self, p: Program):
        self.p = p
        self.decl = {n: {(a, str(i)) for i, a in enumerate(p.nodes[n].args)} for n in p.order}
        self.refs = {n: sorted(r for (m, r) in p.refusals if m == n) for n in p.order}

    def check(self, w: K.World, e: K.Event) -> None:
        p, st = self.p, w.state
        if e.kind == K.Kind.POP:
            n = e.a
            if n not in p.nodes:
                raise UnknownObject(n)
            rec = {(b, t) for (a, b, t) in st.bound if a == n}
            if rec != self.decl[n]:
                raise BindingMismatch(f"{n}: recorded {sorted(rec)} declared {sorted(self.decl[n])}")
            for a in p.nodes[n].args:
                if a in p.nodes and a not in st.committed:
                    raise OperandNotCommitted(f"{n} needs {a}")
        elif e.kind == K.Kind.BIND:
            if e.a not in p.nodes or (e.b, e.tag) not in self.decl[e.a]:
                raise BindingMismatch(f"undeclared binding {e.a} {e.b} {e.tag}")
        elif e.kind == K.Kind.REFUSE:
            if e.a not in p.nodes or e.reason not in self.refs[e.a]:
                raise RefusalMismatch(f"undeclared refusal {e.a} {e.reason}")
        elif e.kind == K.Kind.COLLAPSE:
            if not e.rule.startswith(RULE_PREFIX) or e.rule[len(RULE_PREFIX):] not in p.nodes:
                raise UnknownObject(e.rule)
            n = e.rule[len(RULE_PREFIX):]
            seen = {r for (_pos, r) in st.observed}
            if n not in st.committed:
                raise NotCommitted(n)
            if e.rule in seen:
                raise DuplicateObservation(n)
            for a in p.nodes[n].args:
                if a in p.nodes and RULE_PREFIX + a not in seen:
                    raise MissingObservation(f"{n} needs an observation of {a}")
            if sorted(w.refusals(n)) != self.refs[n]:
                raise RefusalMismatch(n)

    def complete(self, w: K.World) -> None:
        seen = {r for (_pos, r) in w.state.observed}
        for n in self.p.order:
            if n not in w.state.committed or RULE_PREFIX + n not in seen:
                raise Incomplete(n)


# ---------------------------------------------------------------- operators

def _rope(x, base=10000.0, offset=0):
    # x: (..., T, D) with D even; rotate coordinate pairs (2i, 2i+1)
    T, D = x.shape[-2], x.shape[-1]
    pos = torch.arange(offset, offset + T, dtype=x.dtype, device=x.device)
    inv = base ** (-torch.arange(0, D, 2, dtype=x.dtype, device=x.device) / D)
    ang = pos[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


def _masked_softmax(scores, refusals):
    T, S = scores.shape[-2], scores.shape[-1]
    if "causal" in refusals:
        m = torch.ones(T, S, dtype=torch.bool, device=scores.device).triu(S - T + 1)
        scores = scores.masked_fill(m, float("-inf"))
    return torch.softmax(scores, dim=-1)


def _rmsnorm(x, g, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


OPS = {
    "embed": lambda E, ids, **a: E[ids],
    "matmul": lambda x, W, **a: x @ W,
    "add": lambda x, y, **a: x + y,
    "mul": lambda x, y, **a: x * y,
    "scale": lambda x, **a: x * a["c"],
    "silu": lambda x, **a: F.silu(x),
    "gelu": lambda x, **a: F.gelu(x),
    "rmsnorm": lambda x, g, **a: _rmsnorm(x, g, a.get("eps", 1e-6)),
    "split_heads": lambda x, **a: x.view(*x.shape[:-1], a["h"], -1).transpose(-3, -2),
    "merge_heads": lambda x, **a: x.transpose(-3, -2).reshape(*x.shape[:-3], x.shape[-2], -1),
    "swap": lambda x, **a: x.transpose(-1, -2),
    "rope": lambda x, **a: _rope(x, a.get("base", 10000.0)),
    "repeat_heads": lambda x, **a: x.repeat_interleave(a["r"], dim=-3),
    "bmm": lambda x, y, **a: torch.matmul(x, y),
    "cross_entropy": lambda lg, tg, **a: F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1)),
    "logsumexp": lambda x, **a: torch.logsumexp(x, dim=-1),
}
MASKED = {"softmax_masked": _masked_softmax}


class Executor:
    """Replays a history through the base kernel and the verifier; operands are taken from
    the Bind events recorded in the world, not from the declaration."""

    def __init__(self, program: Program):
        self.p = program
        self.v = Verifier(program)

    def _eval(self, w, n, values):
        nd = self.p.nodes[n]
        ops = w.inputs(n)
        missing = [a for a in ops if a not in values]
        if missing:
            raise KeyError(f"no value for {missing}")
        args = [values[a] for a in ops]
        if nd.op in MASKED:
            return MASKED[nd.op](*args, w.refusals(n))
        return OPS[nd.op](*args, **dict(nd.attrs))

    def replay(self, history, bindings: dict, complete: bool = True):
        w, values = self.p.new_world(), dict(bindings)
        for e in history:
            self.v.check(w, e)
            w.submit(e)
            if e.kind == K.Kind.COLLAPSE:
                n = e.rule[len(RULE_PREFIX):]
                values[n] = self._eval(w, n, values)
        if complete:
            self.v.complete(w)
        return values, w

    def run(self, bindings: dict):
        return self.replay(self.p.construction_history(), bindings)
