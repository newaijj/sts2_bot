"""The Python network must give the probabilities the engine recorded.

    check.py ROWS.bin
"""

import sys

import numpy as np
import torch

from train import BASE, N, UP, Rows, read_e2ew

data = Rows(sys.argv[1:2])
net, _ = N.load_checkpoint(BASE)
net.load_state_dict(read_e2ew(UP / "data/e2e/allchar_e2e_d11000_ema0999.e2ew")[1], strict=False)
idx = np.arange(min(len(data), 512))
rb, _, _ = data.batch(idx)
for dev in ("cpu", "mps"):
    with torch.no_grad():
        p = torch.softmax(net.to(dev).policy(N.to_batch(rb, dev)).float(), -1).cpu().numpy()
    worst = max(np.abs(p[i, : len(q)] - q).max() for i, q in ((i, data.read(i)["probs"]) for i in idx))
    print(f"{dev}: {len(idx)} rows, largest probability difference {worst:.1e}")
