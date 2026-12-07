import math, json, torch
from program import Program
from scalar import run_scalar, backward

# next-token loss for a 3-way vocabulary built only from scalar operators:
# logits z_j = x * w_j (embedding scalar x, head weights w_j), loss = -log softmax(z)[t]
p = Program()
for n in ("x", "w0", "w1", "w2"): p.external(n)
z = [p.apply("mul", "x", f"w{j}", name=f"z{j}") for j in range(3)]
e = [p.apply("exp", z[j], name=f"e{j}") for j in range(3)]
s = p.apply("add", e[0], e[1], name="s01"); s = p.apply("add", s, e[2], name="s")
ri = p.apply("recip", s, name="rs")
pr = p.apply("mul", e[1], ri, name="p1")        # target token is 1
lp = p.apply("log", pr, name="logp")
loss = p.apply("neg", lp, name="loss")
vals, popped = run_scalar(p, {"x": 0.7, "w0": 0.3, "w1": -0.4, "w2": 0.9})
g = backward(p, vals, popped, "loss")
xt = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
wt = torch.tensor([0.3, -0.4, 0.9], dtype=torch.float64, requires_grad=True)
L = -torch.log_softmax(xt * wt, 0)[1]; L.backward()
print(json.dumps({"loss_scalar": vals["loss"], "loss_torch": L.item(),
  "dx": [g["x"], xt.grad.item()], "dw": [[g[f"w{j}"] for j in range(3)], wt.grad.tolist()],
  "x_used_by": 3}, indent=1))
