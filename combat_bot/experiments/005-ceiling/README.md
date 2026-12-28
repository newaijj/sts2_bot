# 005: how many of the lost fights could have been won?

Written 2026-12-28, before the run.

**Question.** `strong` wins 77% of the development fights. The decks are random,
so some fights cannot be won by anyone. How much of the other 23% is left to
win?

**Arm.** `peek`: a cheat, not a player. It tries up to 8 moves, a potion and 32
whole-turn lines at every decision and plays each out in the fight's real
future, draw order and dice included, then keeps the best line. By construction
it never ends below the bare network in the same fight. On 12 fights tried
beforehand it was at or above the network in all 12.

**Reading it.** An honest player cannot be expected to win more often than the
best play with the future known. `peek` is not quite that best play, since it
only finds lines near the network's, so its win rate is an estimate of the
ceiling and not a proof of one. The gap between `strong` and `peek` is part
missing skill and part luck, and this run cannot split the two.

**Decision.** If `peek` wins less than 85% of the 400 fights, `strong` is within
8 points of what these fights allow, and Ironclad work stops in favour of the
other characters. If it wins more, the room may be real, and improving the
network the rollouts use (training on fights like these) is worth trying.


## Result (2026-12-28)

400 fights, no errors. Per-fight results are in `results.jsonl`; `net` and
`strong` are in 001's.

| player | win rate | utility | bosses | elites | normal |
|---|---|---|---|---|---|
| `net` | 71.8% | 0.628 | 37.5% | 76.8% | 91.4% |
| `strong` | 77.0% | 0.689 | 47.5% | 80.0% | 94.6% |
| `peek` (cheats) | 85.0% | 0.780 | 60.8% | 90.5% | 97.8% |

`peek` against `strong`: +8.0 points (1.4), utility +0.091 (0.012). It wins 33
fights that `strong` loses and loses 1 that `strong` wins. 59 fights are won by
none of the players.

The win rate landed exactly on the 85% line of the decision, so the rule does
not pick a side. What it does say: about 15% of these fights look lost even with
the future known, and `strong` has closed 40% of the way from the network to
that ceiling. The remaining 8 points are an upper estimate of what better play
could add, since part of them is luck that no honest player can have.

`peek` is not a perfect ceiling: in 34 fights `strong` ended with a higher
utility, so its own search misses lines too.
