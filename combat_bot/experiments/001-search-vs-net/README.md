# 001: does play-time search beat the bare network on arbitrary decks?

Written 2026-12-28, before the run.

**Question.** On random Ironclad decks and set-ups at Ascension 10, does playing
out the fight in resampled worlds before each hesitant move beat the published
network's own first choice?

**Prior.** Spire Mentor reports that this kind of search helps on decks its
network built itself. Nobody has reported it on arbitrary decks, where the
network is out of its training distribution.

**Arms.** All use the same weights (`allchar_e2e_d11000_ema0999`), v0.115.0.

| arm | what |
|---|---|
| `net` | the network's top move, no search (the comparator) |
| `search` | Spire Mentor's published settings: 4 moves plus a potion, 4 worlds, then 8 more to confirm |
| `strong` | 6 moves plus a potion, 8, 8 and 16 worlds, and searches at more decisions |

**Panel.** `bench/ironclad_dev.jsonl`, 400 fights, one world each. The test
panel is not touched.

**Score.** Utility per fight: 0 for a loss; for a win, 1 plus 0.005 per
HP-equivalent gained or lost (HP, potions at 10 HP, gold, max HP, stolen cards,
permanent card growth). Paired by fight.

**Power.** The unit is a fight. A 40-fight smoke test gave a paired standard
error of 0.030, so 400 fights give about 0.0095 and can resolve about 0.02.

**Read rule.** An arm beats `net` if its paired utility gain is more than two
standard errors above zero AND its win rate is not more than two standard errors
below. `strong` beats `search` by the same rule. Otherwise it is a null.

**Decision.** If a search arm passes, it becomes the teacher for training and
the play-time player. If neither passes, more search is not the way forward on
arbitrary decks and training on results comes first.

## Result (2026-12-28)

400 fights, about 45 minutes with 6 threads. Per-fight records: `results.jsonl`.
Differences are paired by fight, with standard errors in brackets.

| arm | wins | utility | HP change when won | win rate vs `net` | utility vs `net` | seconds per fight, one thread |
|---|---|---|---|---|---|---|
| `net` | 71.8% | 0.628 | -17.4 | | | 0.1 |
| `search` | 75.2% | 0.672 | -15.1 | +3.5 points (1.3) | +0.044 (0.010) | 10.9 |
| `strong` | 77.0% | 0.689 | -14.7 | +5.2 points (1.5) | +0.061 (0.012) | 30.1 |

`strong` against `search`: +1.8 points (0.9), utility +0.017 (0.008), 2.3
standard errors.

By the read rule both search arms pass, and `strong` passes against `search`,
though only just. `strong` is the player to beat. The gain is larger on "wild"
decks (+0.085, 0.017) than on "drift" decks (+0.036, 0.015). Boss fights are the
weak spot: 37.5% for `net`, 47.5% for `strong`.

These fights are random, not decks a good player would bring, so the win rates
say how the players compare and not how often a real run would be won.
