# 007: do several networks voting beat one?

A quick look on the development fights on 2026-12-28, without a rule written
beforehand. Upstream publishes two more networks that play Ironclad: `ironclad`
(9.0B decisions, Ironclad only) and `allchar-d4500` (an earlier checkpoint of
ours). The logits are averaged and the top move played, no search.

| networks | win rate | utility | utility against ours (se) |
|---|---|---|---|
| ours (`allchar-d11000`) | 71.8% | 0.628 | |
| `ironclad` | 70.8% | 0.623 | -0.005 (0.012) |
| `allchar-d4500` | 70.5% | 0.617 | -0.011 (0.010) |
| ours + `ironclad` | 71.8% | 0.629 | +0.001 (0.010) |
| ours + `allchar-d4500` | 70.5% | 0.619 | -0.009 (0.007) |
| all three | 70.0% | 0.615 | -0.014 (0.010) |

**Null.** No sign of a gain, at two or three times the cost, so it was not taken
to the searching player. One caveat: `ironclad` was trained without some input
columns that ours fills in, and voting feeds it those; alone, it scores the same
either way (0.622 and 0.623) but ends 84 of 400 fights differently.

`combat-bot` still accepts several weight files joined by commas.
