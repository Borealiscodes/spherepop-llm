"""A scalar reverse-mode engine derived from a SpherePOP construction history.

Each operator carries a forward rule and a local derivative rule. The backward pass
visits committed nodes in reverse Pop order and accumulates gradients with +=,
so an input used by several nodes receives the sum of its contributions."""
import math
import kernel as K
from program import Program, RULE_PREFIX

FWD = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "neg": lambda a: -a,
    "exp": lambda a: math.exp(a),
    "log": lambda a: math.log(a),
    "recip": lambda a: 1.0 / a,
    "tanh": lambda a: math.tanh(a),
}
# local partial derivatives given operand values a (list) and output y
BWD = {
    "add": lambda a, y: [1.0, 1.0],
    "mul": lambda a, y: [a[1], a[0]],
    "neg": lambda a, y: [-1.0],
    "exp": lambda a, y: [y],
    "log": lambda a, y: [1.0 / a[0]],
    "recip": lambda a, y: [-y * y],
    "tanh": lambda a, y: [1.0 - y * y],
}


def run_scalar(prog: Program, bindings: dict):
    """Forward values from the history, then reverse accumulation. Returns (values, grads)."""
    world = prog.new_world()
    vals = dict(bindings)
    popped = []
    for e in prog.construction_history():
        world.submit(e)
        if e.kind == K.Kind.POP:
            popped.append(e.a)
        if e.kind == K.Kind.COLLAPSE:
            nd = prog.nodes[e.rule[len(RULE_PREFIX):]]
            vals[nd.name] = FWD[nd.op](*[vals[a] for a in world.inputs(nd.name)])
    return vals, popped


def backward(prog: Program, vals: dict, popped: list, root: str):
    grad = {k: 0.0 for k in vals}
    grad[root] = 1.0
    for n in reversed(popped):
        nd = prog.nodes[n]
        a = [vals[x] for x in nd.args]
        local = BWD[nd.op](a, vals[n])
        for x, d in zip(nd.args, local):
            grad[x] += grad[n] * d
    return grad
