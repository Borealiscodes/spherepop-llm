import torch, json
from program import _rope
torch.manual_seed(0)
q = torch.randn(16, dtype=torch.float64); k = torch.randn(16, dtype=torch.float64)
def at(x, pos):
    buf = x.expand(pos + 1, 16).clone(); return _rope(buf)[pos]
dots = {(m, n): (at(q, m) @ at(k, n)).item() for m in (3, 10, 25) for n in (m + 4,)}
print(json.dumps({"same_offset_4": list(dots.values()), "norm_before_after": [q.norm().item(), at(q, 40).norm().item()]}))
print((at(q, 5) @ at(k, 5 + 4)).item(), (at(q, 20) @ at(k, 20 + 7)).item(), (at(q, 3) @ at(k, 3 + 7)).item())
