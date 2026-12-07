"""A decoding session as a SpherePOP world, with transactional feeding.

Position slots form the finite option space. Feeding a token proposes, atomically, the
bindings that record the prefix, the token and the cache version, a Pop of the slot, and an
observation under the certified rule kv. The cache is published only after the model has
run and the proposal has been accepted. Cache validity is checked before every reuse."""
import hashlib, struct
import torch
import kernel as K
from attn import LM
from ledger import tensor_digest


def cache_version(model: LM) -> str:
    """Version of exactly the parameters a cached key or value depends on: the embedding
    and every block. The final normalization and the output matrix are excluded."""
    sd = {k: v for k, v in model.state_dict().items() if k.startswith("emb.") or k.startswith("blocks.")}
    return tensor_digest(sd)


class StaleCache(Exception):
    pass


class Session:
    def __init__(self, model: LM, slots: int):
        self.m, self.slots = model, slots
        self.world = K.World({f"pos{i}" for i in range(slots)}, {"kv"})
        self.caches = [dict() for _ in model.blocks]
        self.version = cache_version(model)
        self.tokens = []

    def validate(self):
        """Refuse every retained observation if the cache version no longer matches."""
        cur = cache_version(self.m)
        if cur != self.version:
            for t in range(len(self.tokens)):
                self.world.submit(K.Refuse(f"pos{t}", f"stale-kv:{self.version[:12]}->{cur[:12]}"))
            raise StaleCache(f"{len(self.tokens)} slots observed under an earlier version")
        return True

    @torch.no_grad()
    def feed(self, token: int):
        t = len(self.tokens)
        if not isinstance(token, int) or not (0 <= token < self.m.c.vocab):
            raise ValueError(f"token {token!r} outside the vocabulary")
        if t >= self.slots:
            raise K.PopOutsideOptionSpace(f"no free slot after {self.slots} positions")
        self.validate()                                      # before any reuse of the cache
        tmp = [dict(c) for c in self.caches]                 # staged numerical state
        logits = self.m(torch.tensor([[token]]), tmp, t)[0, -1]
        slot = f"pos{t}"
        proposal = [K.Bind(slot, f"token:{token}", "token"), K.Bind(slot, f"version:{self.version}", "version")]
        if t > 0:
            proposal.append(K.Bind(slot, f"pos{t-1}", "prev"))
        proposal += [K.Pop(slot), K.Collapse("kv")]
        self.world.propose(proposal)                         # atomic; raises before any publication
        self.caches, self.tokens = tmp, self.tokens + [token]
        return logits

    def rebuild(self):
        """A stale session cannot be repaired in place, since its history is irreversible;
        a new session is built by feeding the same tokens under the current parameters."""
        s = Session(self.m, self.slots)
        for tok in self.tokens:
            s.feed(tok)
        return s
