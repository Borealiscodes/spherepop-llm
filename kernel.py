"""Base kernel for SpherePOP worlds, following the normative core of the specification
(four event kinds, additive fields, atomic proposals, pure transition function) and the
SPHIST/1 canonical envelope. Application policy lives outside this file."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class Kind(IntEnum):
    POP = 0
    REFUSE = 1
    BIND = 2
    COLLAPSE = 3


@dataclass(frozen=True)
class Event:
    kind: Kind
    a: Optional[str] = None
    b: Optional[str] = None
    tag: str = ""
    reason: str = ""
    rule: Optional[str] = None


def Pop(a):
    return Event(Kind.POP, a=a)


def Refuse(a, reason, b=None):
    return Event(Kind.REFUSE, a=a, b=b, reason=reason)


def Bind(a, b, tag=""):
    return Event(Kind.BIND, a=a, b=b, tag=tag)


def Collapse(rule):
    return Event(Kind.COLLAPSE, rule=rule)


class ArbiterError(Exception):
    pass


class Malformed(ArbiterError):
    pass


class PopOutsideOptionSpace(ArbiterError):
    pass


class RefuseWithoutReason(ArbiterError):
    pass


class UncertifiedCollapseRule(ArbiterError):
    pass


@dataclass(frozen=True)
class State:
    option_space: frozenset
    committed: frozenset = frozenset()
    bound: frozenset = frozenset()
    refused: tuple = ()
    observed: tuple = ()


def _is_name(x):
    return isinstance(x, str) and x != ""


def check_shape(e: Event) -> None:
    """Field-level well-formedness: exhaustive over kinds, rejects anything else."""
    if not isinstance(e, Event) or not isinstance(e.kind, Kind):
        raise Malformed("unknown event kind")
    if e.kind == Kind.POP:
        if not _is_name(e.a):
            raise Malformed("Pop requires an object")
    elif e.kind == Kind.REFUSE:
        if not _is_name(e.a):
            raise Malformed("Refuse requires an object")
        if e.b is not None and not _is_name(e.b):
            raise Malformed("Refuse second operand must be an object")
        if not isinstance(e.reason, str) or e.reason == "":
            raise RefuseWithoutReason(str(e.a))
    elif e.kind == Kind.BIND:
        if not (_is_name(e.a) and _is_name(e.b)) or not isinstance(e.tag, str):
            raise Malformed("Bind requires two objects and a tag")
    elif e.kind == Kind.COLLAPSE:
        if not _is_name(e.rule):
            raise Malformed("Collapse requires a rule")
    else:
        raise Malformed("unknown event kind")


def apply(state: State, e: Event, pos: int) -> State:
    """The pure transition function. Exhaustive over the four kinds."""
    if e.kind == Kind.POP:
        return State(state.option_space - {e.a}, state.committed | {e.a}, state.bound,
                     state.refused, state.observed)
    if e.kind == Kind.REFUSE:
        return State(state.option_space, state.committed, state.bound,
                     state.refused + ((pos, e.a, e.reason),), state.observed)
    if e.kind == Kind.BIND:
        return State(state.option_space, state.committed, state.bound | {(e.a, e.b, e.tag)},
                     state.refused, state.observed)
    if e.kind == Kind.COLLAPSE:
        return State(state.option_space, state.committed, state.bound, state.refused,
                     state.observed + ((pos, e.rule),))
    raise Malformed("unknown event kind")


class World:
    """A world with an arbiter. Proposals are atomic: a rejected proposal leaves H unchanged."""

    def __init__(self, omega0, certified_rules):
        self.omega0 = frozenset(omega0)
        self.rules = frozenset(certified_rules)
        self.state = State(self.omega0)
        self.history: list[Event] = []

    def _validate_in(self, state: State, e: Event, popped_here: set) -> None:
        check_shape(e)
        if e.kind == Kind.POP:
            if e.a not in state.option_space or e.a in popped_here:
                raise PopOutsideOptionSpace(e.a)
        elif e.kind == Kind.COLLAPSE and e.rule not in self.rules:
            raise UncertifiedCollapseRule(e.rule)

    def propose(self, events) -> None:
        events = list(events)
        st, popped = self.state, set()
        pos = len(self.history)
        for e in events:                       # well-formedness against the hypothetical state
            self._validate_in(st, e, popped)
            if e.kind == Kind.POP:
                popped.add(e.a)
            st = apply(st, e, pos)
            pos += 1
        self.state = st                        # accepted: append as one indivisible step
        self.history.extend(events)

    def submit(self, e: Event) -> None:
        self.propose([e])

    def possibility(self) -> int:
        """Pi = |option space| + number of Pops; conserved and equal to |Omega_0|."""
        return len(self.state.option_space) + len(self.state.committed)

    def refusals(self, x: str) -> list:
        return [r for (_p, a, r) in self.state.refused if a == x]

    def inputs(self, x: str) -> list:
        """Operands recorded for x by Bind events whose tag is an operand slot number."""
        pairs = [(int(t), b) for (a, b, t) in self.state.bound if a == x and t.isdigit()]
        return [b for (_t, b) in sorted(pairs)]

    def envelope(self, ids=None) -> bytes:
        return encode_sphist1(self.omega0, self.rules, self.history, ids)

    def digest(self) -> str:
        return fnv1a64_hex(self.envelope())


def replay(omega0, history, certified_rules) -> World:
    """replay(H, Omega_0) = fold(apply, S_0, H), submitted as one proposal per event."""
    w = World(omega0, certified_rules)
    for e in history:
        w.submit(e)
    return w


# ------------------------------------------------------------------ SPHIST/1

def fnv1a64_hex(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def _object_ids(omega0, history, ids):
    if ids is not None:
        return ids
    names = set(omega0)
    for e in history:
        for x in (e.a, e.b):
            if x is not None:
                names.add(x)
    if all(n.isdigit() for n in names):
        return {n: int(n) for n in names}
    return {n: i + 1 for i, n in enumerate(sorted(names))}


def encode_sphist1(omega0, rules, history, ids=None) -> bytes:
    ids = _object_ids(omega0, history, ids)
    out = bytearray(b"SPHIST1\x00")
    om = sorted(ids[x] for x in omega0)
    out += struct.pack(">I", len(om)) + b"".join(struct.pack(">Q", x) for x in om)
    rl = sorted(r.encode() for r in rules)
    out += struct.pack(">I", len(rl))
    for r in rl:
        out += struct.pack(">I", len(r)) + r
    out += struct.pack(">I", len(history))
    s = lambda t: struct.pack(">I", len(t.encode())) + t.encode()
    for e in history:
        out += bytes([int(e.kind)])
        if e.kind == Kind.POP:
            out += struct.pack(">Q", ids[e.a])
        elif e.kind == Kind.REFUSE:
            out += struct.pack(">Q", ids[e.a]) + (b"\x01" + struct.pack(">Q", ids[e.b]) if e.b else b"\x00") + s(e.reason)
        elif e.kind == Kind.BIND:
            out += struct.pack(">QQ", ids[e.a], ids[e.b]) + s(e.tag)
        else:
            out += s(e.rule)
    return bytes(out)
