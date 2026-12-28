"""Teach the network the moves the search found.

    train.py OUT_DIR ROWS.bin [ROWS.bin ...] [--init FILE.e2ew] [--epochs 2] ...

Loss: cross-entropy to the target of `rows.py` (the network's own preference,
shifted by each move's measured edge). Unsearched decisions keep the old
preference as their target, which holds the network in place elsewhere. Rows are
split by fight, so validation fights are never trained on. Writes
`net.e2ew` (weights averaged over training) and `log.json`.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
UP = HERE.parent / "third_party/spire-mentor/sts2-pycli"
sys.path[:0] = [str(HERE), str(UP / "python")]
from ppo.e2e import net as N  # noqa: E402

from rows import Rows  # noqa: E402

BASE = UP.parent / "weights/allchar_e2e_d11000_ema0999.pt"


def read_e2ew(path: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[8:12])[0]
    h = json.loads(b[12 : 12 + n])
    d = b[12 + n :]
    return h, {t["name"]: torch.from_numpy(np.frombuffer(d, "<f4", count=int(np.prod(t["shape"])), offset=t["offset"]).reshape(t["shape"]).copy()) for t in h["tensors"]}


def write_e2ew(path: Path, like: dict, state: dict[str, torch.Tensor], source: str) -> None:
    h = {**like, "source": source, "source_sha256": None}
    hb = json.dumps(h, sort_keys=True).encode()
    with open(path, "wb") as f:
        f.write(b"E2EW" + struct.pack("<II", 1, len(hb)) + hb)
        for t in h["tensors"]:
            a = state[t["name"]].detach().cpu().numpy().astype("<f4")
            assert list(a.shape) == t["shape"], t["name"]
            f.write(a.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--init", type=Path, default=UP / "data/e2e/allchar_e2e_d11000_ema0999.e2ew")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    data = Rows(a.rows)
    head, init = read_e2ew(a.init)
    net, _ = N.load_checkpoint(BASE)
    missing = net.load_state_dict(init, strict=False)
    assert not missing.unexpected_keys and all(k.startswith("value.") or k == "priv_id_gain" for k in missing.missing_keys), missing
    net.to(a.device)
    params = [p for k, p in net.named_parameters() if k in init and k != "prior"]
    avg = {k: v.detach().clone() for k, v in net.state_dict().items() if k in init}

    fights = np.unique(data.fight)
    val_f = rng.permutation(fights)[: max(1, int(len(fights) * a.val))]
    is_val = np.isin(data.fight, val_f)
    val, train = np.flatnonzero(is_val), np.flatnonzero(~is_val)
    steps = max(1, int(a.epochs * len(train) / a.batch))
    print(f"{len(data)} rows ({int(data.searched.sum())} searched) from {len(fights)} fights; {len(val)} rows held out; {steps} steps", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))

    def forward(idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Similar lengths together would pad less, but batches are small.
        rb, tgt, edge = data.batch(idx)
        b = N.to_batch(rb, a.device, len_buckets=None, opt_buckets=None, pool_buckets=None, priv_buckets=None, ppool_buckets=None)
        logp = torch.log_softmax(net.policy(b).float(), -1).clamp(min=-30)
        return logp, torch.from_numpy(tgt).to(a.device), torch.from_numpy(edge).to(a.device)

    @torch.no_grad()
    def evaluate(state: dict[str, torch.Tensor] | None = None) -> dict[str, float]:
        """On held-out searched rows: the excess loss over the target's own
        entropy, and the measured edge of the top move over the first network's."""
        keep = None
        if state is not None:
            keep = {k: v.detach().clone() for k, v in net.state_dict().items() if k in state}
            net.load_state_dict(state, strict=False)
        net.eval()
        kl, gain, n = 0.0, 0.0, 0
        v = val[data.searched[val]]
        for i in range(0, len(v), 512):
            logp, tgt, edge = forward(v[i : i + 512])
            kl += float((tgt * (tgt.clamp(min=1e-9).log() - logp)).sum())
            gain += float(edge.gather(1, logp.argmax(-1, keepdim=True)).sum())
            n += len(tgt)
        if keep is not None:
            net.load_state_dict(keep, strict=False)
        net.train()
        return {"kl": kl / max(n, 1), "edge": gain / max(n, 1)}

    log = [{"step": 0, **evaluate()}]
    print(log[-1], flush=True)
    t0, running = time.time(), 0.0
    order = np.concatenate([rng.permutation(train) for _ in range(int(np.ceil(a.epochs)) + 1)])
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        logp, tgt, _ = forward(order[s * a.batch : (s + 1) * a.batch])
        loss = -(tgt * logp).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        decay = min(0.998, (s + 1) / (s + 10))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                if k in avg:
                    avg[k].lerp_(v, 1 - decay)
        running += float(loss.detach())
        if (s + 1) % max(1, steps // 10) == 0 or s + 1 == steps:
            log.append({"step": s + 1, "loss": running / max(1, steps // 10), "s": time.time() - t0, **evaluate(avg)})
            running = 0.0
            print(log[-1], flush=True)
    write_e2ew(a.out / "net.e2ew", head, avg, f"combat-bot {a.out.name}")
    (a.out / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}, indent=1))


if __name__ == "__main__":
    main()
