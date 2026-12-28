"""Read the training rows `combat-bot bench --dump` writes (`engine/src/dump.rs`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MAGIC = 0x54325253
N_CAT, N_CONT = 32, 210
HEAD = 40

#: Prior spread of one world's utility difference, and its weight in worlds.
V0, K0 = 0.15**2, 2.0
#: Prior spread of a move's true edge, and the edge worth one unit of log-odds.
S0, TAU = 0.05, 0.02


def _sizes(h: np.ndarray) -> list[int]:
    nt, na, np_, nz, ne = (int(x) for x in h[1:6])
    return [nt * N_CAT * 2, nz * 4, nz * 2, nt, nt, na * 2, na, np_ * 2, np_ * 2, np_ * 2, na * 4] + [ne * 4] * 4


class Rows:
    """Random access to the records of one or more files."""

    def __init__(self, paths: list[str | Path]) -> None:
        self.buf = [np.memmap(p, np.uint8, "r") for p in paths]
        at: list[tuple[int, int]] = []
        heads = []
        for f, b in enumerate(self.buf):
            o = 0
            while o + HEAD <= len(b):
                h = np.frombuffer(b[o : o + HEAD].tobytes(), "<u4")
                if h[0] != MAGIC:
                    raise ValueError(f"{paths[f]}: no record at byte {o}")
                n = HEAD + sum(_sizes(h))
                if o + n > len(b):
                    break  # a file still being written
                at.append((f, o))
                heads.append(h)
                o += n
        self.at = at
        self.head = np.array(heads).reshape(-1, 10)

    def __len__(self) -> int:
        return len(self.at)

    @property
    def fight(self) -> np.ndarray:
        return self.head[:, 6]

    @property
    def searched(self) -> np.ndarray:
        return self.head[:, 5] > 0

    def read(self, i: int) -> dict[str, np.ndarray]:
        f, o = self.at[i]
        h = self.head[i]
        sz = _sizes(h)
        raw = self.buf[f][o + HEAD : o + HEAD + sum(sz)].tobytes()
        types = ["<i2", "<u4", "<f2", "u1", "u1", "<u2", "u1", "<u2", "<u2", "<f2", "<f4", "<f4", "<f4", "<f4", "<f4"]
        names = ["cat", "ci", "cv", "sec", "tok_flags", "cls_tok", "cls_kind", "pool_tok", "pool_vid", "pool_w", "probs", "e_cls", "e_n", "e_mean", "e_se"]
        out, p = {}, 0
        for n, t, s in zip(names, types, sz):
            out[n] = np.frombuffer(raw, t, count=s // np.dtype(t).itemsize, offset=p)
            p += s
        out["cat"] = out["cat"].reshape(-1, N_CAT)
        c = np.zeros(len(out["sec"]) * N_CONT, np.float16)
        c[out.pop("ci")] = out.pop("cv")
        out["cont"] = c.reshape(-1, N_CONT)
        return out

    def batch(self, idx: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        """`(row batch for ppo.e2e.net.to_batch, target probabilities, raw
        measured edges, the generating network's probabilities)`, the last three
        `[rows, classes]` padded with zeros."""
        rs = [self.read(int(i)) for i in idx]
        b = len(rs)
        cat = lambda k: np.concatenate([r[k] for r in rs])  # noqa: E731
        rb = {k: cat(k) for k in ("cat", "cont", "sec", "tok_flags", "cls_tok", "cls_kind", "pool_tok", "pool_vid", "pool_w")}
        rb["n_tok"] = np.array([len(r["sec"]) for r in rs])
        rb["n_classes"] = np.array([len(r["cls_tok"]) for r in rs])
        rb["n_pool"] = np.array([len(r["pool_tok"]) for r in rs])
        rb["is_combat"] = np.ones(b, bool)
        rb["dtype"] = rb["n_priv"] = rb["n_ppool"] = np.zeros(b, np.int64)
        rb.update(pcat=np.zeros((0, N_CAT), np.int16), pcont=np.zeros((0, N_CONT), np.float16), psec=np.zeros(0, np.uint8),
                  ppool_tok=np.zeros(0, np.uint16), ppool_vid=np.zeros(0, np.uint16), ppool_w=np.zeros(0, np.float16))
        a = int(rb["n_classes"].max())
        target, edge, prior = (np.zeros((b, a), np.float32) for _ in range(3))
        for i, r in enumerate(rs):
            n = len(r["probs"])
            e = np.zeros(n)
            if len(r["e_cls"]):
                k = r["e_cls"].astype(int)
                e[k] = shrink(r["e_n"], r["e_mean"], r["e_se"])
                edge[i, k] = r["e_mean"]
            prior[i, :n] = r["probs"]
            z = np.log(np.clip(r["probs"], 1e-9, 1)) + e / TAU
            z = np.exp(z - z.max())
            target[i, :n] = z / z.sum()
        return rb, target, edge, prior


def shrink(n: np.ndarray, mean: np.ndarray, se: np.ndarray) -> np.ndarray:
    """The measured edges pulled toward zero by how uncertain they are."""
    n = np.maximum(n.astype(np.float64), 1)
    var = ((n - 1) * se.astype(np.float64) ** 2 * n + K0 * V0) / (n - 1 + K0)
    return mean * S0**2 / (S0**2 + var / n)
