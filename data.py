"""A synthetic character corpus with long-range agreement, generated from a small grammar."""
import random
import torch

ADJ = ["red", "old", "tiny", "calm", "bold"]
NOUN = [("fox", "foxes"), ("owl", "owls"), ("cat", "cats"), ("crow", "crows"), ("hare", "hares")]
VERB = [("sees", "see"), ("hears", "hear"), ("calls", "call"), ("finds", "find")]
INTR = [("runs", "run"), ("waits", "wait"), ("sleeps", "sleep"), ("hides", "hide")]


def sentence(rng):
    sing = rng.random() < 0.5
    n = rng.choice(NOUN); noun = n[0] if sing else n[1]
    s = f"the {rng.choice(ADJ)} {noun}"
    if rng.random() < 0.7:        # a relative clause with its own, possibly different, number
        s2 = rng.random() < 0.5; n2 = rng.choice(NOUN)
        v = rng.choice(VERB)
        s += f" that {v[0] if sing else v[1]} the {n2[0] if s2 else n2[1]}"
    s += " " + rng.choice(INTR)[0 if sing else 1] + " ."
    return s


def corpus(n_chars, seed):
    rng = random.Random(seed)
    out, total = [], 0
    while total < n_chars:
        s = sentence(rng) + " "
        out.append(s); total += len(s)
    return "".join(out)


class Vocab:
    def __init__(self):
        text = corpus(20000, 0)
        self.chars = sorted(set(text))
        self.idx = {c: i for i, c in enumerate(self.chars)}

    def enc(self, s):
        return torch.tensor([self.idx[c] for c in s])

    def dec(self, t):
        return "".join(self.chars[i] for i in t.tolist())


def batches(data, T, B, gen):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix]); y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y
