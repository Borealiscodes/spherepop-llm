"""Session tests: cache validity before reuse, transactional feeding, dependency-scoped versions."""
import json, torch
import kernel as K
from attn import *
from session import *

torch.manual_seed(0)
res = {}
def fresh():
    m = LM(LMCfg(attn="mla", vocab=40)).eval(); return m, Session(m, 8)

# 1. a parameter outside the cache's dependencies does not invalidate it
m, s = fresh()
for t in [3, 5, 7]: s.feed(t)
with torch.no_grad(): m.head.weight.add_(0.01)
s.feed(9)                                     # accepted: the output matrix is not a cache dependency
res["head_update_then_feed"] = "accepted"

# 2. a parameter the cache depends on invalidates it before reuse
m, s = fresh()
for t in [3, 5, 7]: s.feed(t)
before = (len(s.world.history), len(s.tokens))
with torch.no_grad(): m.emb.weight[3].add_(0.5)
try: s.feed(9); res["embedding_update_then_feed"] = "accepted"
except StaleCache: res["embedding_update_then_feed"] = "StaleCache"
res["stale_refusals_recorded"] = len(s.world.state.refused)
res["tokens_unchanged_after_stale"] = len(s.tokens) == before[1]
assert res["embedding_update_then_feed"] == "StaleCache"
s2 = s.rebuild()                              # a new session under current parameters
res["rebuild_tokens"] = len(s2.tokens)
ref = [dict() for _ in m.blocks]; full = m(torch.tensor([s.tokens]), ref, 0)[0, -1]
res["rebuilt_logits_match_uncached"] = (s2.feed(11) - m(torch.tensor([s.tokens + [11]]))[0, -1]).abs().max().item() < 1e-5

# 3. invalid input leaves the session unchanged
m, s = fresh()
for t in [1, 2]: s.feed(t)
snap = (len(s.world.history), list(s.tokens), s.caches[0]["c"].shape)
for name, tok in (("token_out_of_range", 40), ("negative_token", -1)):
    try: s.feed(tok); res[name] = "accepted"
    except ValueError: res[name] = "ValueError"
    assert (len(s.world.history), list(s.tokens), s.caches[0]["c"].shape) == snap
for t in range(6): s.feed(t)
snap = (len(s.world.history), list(s.tokens))
try: s.feed(1); res["capacity_exhausted"] = "accepted"
except K.PopOutsideOptionSpace: res["capacity_exhausted"] = "PopOutsideOptionSpace"
assert (len(s.world.history), list(s.tokens)) == snap
res["possibility_conserved"] = s.world.possibility() == 8
print(json.dumps(res, indent=1))
