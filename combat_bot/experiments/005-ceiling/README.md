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
