"""A hash-chained ledger of training steps and checkpoint verification."""
import hashlib, json, struct, torch


def tensor_digest(params: dict) -> str:
    """Full SHA-256 over framed records: name, dtype, shape, and raw bytes."""
    h = hashlib.sha256()
    for k in sorted(params):
        t = params[k].detach().cpu().contiguous()
        meta = json.dumps([k, str(t.dtype), list(t.shape)]).encode()
        h.update(struct.pack(">I", len(meta))); h.update(meta)
        raw = t.numpy().tobytes()
        h.update(struct.pack(">Q", len(raw))); h.update(raw)
    return h.hexdigest()


class Ledger:
    def __init__(self, genesis: str):
        self.entries = []
        self.head = hashlib.sha256(genesis.encode()).hexdigest()

    def append(self, step, version_before, history_digest, loss, version_after):
        rec = {"step": step, "before": version_before, "history": history_digest,
               "loss": repr(float(loss)), "after": version_after, "prev": self.head}
        self.head = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
        self.entries.append(rec)

    @staticmethod
    def verify(genesis: str, entries, head) -> bool:
        h = hashlib.sha256(genesis.encode()).hexdigest()
        prev_after = None
        for rec in entries:
            if rec["prev"] != h: return False
            if prev_after is not None and rec["before"] != prev_after: return False
            h = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest(); prev_after = rec["after"]
        return h == head


def save_checkpoint(path, params, ledger, genesis):
    torch.save({"params": {k: v.detach() for k, v in params.items()}, "entries": ledger.entries,
                "head": ledger.head, "genesis": genesis}, path)


def verify_checkpoint(path):
    ck = torch.load(path)
    chain = Ledger.verify(ck["genesis"], ck["entries"], ck["head"])
    version = tensor_digest(ck["params"]) == ck["entries"][-1]["after"]
    return {"chain_intact": chain, "parameters_match_last_version": version}
