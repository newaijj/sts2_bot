# 004: the player on the held-out fights

Written 2026-12-28, before the run.

**Question.** What does the chosen player score on fights nothing was tuned on,
and does its gain over the bare network hold there?

**Arms.** `strong`, chosen in 001 and kept in 003, and `net`, the bare network.

**Panel.** `bench/ironclad_test.jsonl`, 400 fights made the same way as the
development panel (Ironclad, Ascension 10, random decks), one world each. Never
run before. It is run once, and later players need a new held-out panel.

**Read rule.** The gain holds if `strong`'s utility is more than two standard
errors above `net`'s, and its win rate is higher. Whatever comes out is the
number reported.


## Result (2026-12-28)

400 fights each, no errors. Per-fight results are in `results.jsonl`.

| player | win rate | utility | HP change when it wins | one thread, s a fight |
|---|---|---|---|---|
| `net` | 63.2% | 0.553 | -17.2 | 0.1 |
| `strong` | 68.5% | 0.608 | -15.1 | 31 |

`strong` against `net`: win rate +5.2 points (1.2), utility +0.055 (0.010), 5.5
standard errors. The rule is met, and the gain is the one seen on the
development panel (+5.2 points, +0.061). Normal fights 94.7%, elites 70.5%,
bosses 28.2%.

The levels are lower than on the development panel for both players (`net` won
71.8% there), so this is the panel and not the player: `net` was never tuned on
either. `net` wins 68.9% of 4,000 other fights from the same generator, which
puts the development panel a little above the average and this one below it. On
a typical panel `strong` would be expected near 74%, but the held-out number is
68.5%.
