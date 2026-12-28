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
