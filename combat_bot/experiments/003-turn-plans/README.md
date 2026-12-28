# 003: where should more play-time compute go?

Written 2026-12-28, before the run.

**Question.** `strong` (001) judges one move at a time and lets the network
finish the turn, so it cannot see a move that only pays off with a follow-up the
network would not play. Does drawing whole-turn lines from the network and
judging those beat spending the same time on more playouts of single moves? Does
either beat `strong`?

**Arms.** Same network, same 400 development fights, v0.115.0. All search where
`strong` does, and take a challenger only if it is one standard error ahead.

| arm | what |
|---|---|
| `strong` | 6 moves plus a potion; 8, 8 and 16 worlds (from 001) |
| `wide` | the same moves; 20, 20 and 40 worlds |
| `plans` | the same moves plus up to 32 whole-turn lines, drawn from the network at temperatures 1.5 and 3; 12, 12 and 24 worlds. The winning line is kept for the rest of the turn unless a later search beats it |

`wide` and `plans` are meant to cost about the same, 45 s a fight on one thread.
The report gives the measured cost.

**Score.** Utility as in 001, paired by fight.

**Power.** `strong` against `search` had a standard error of 0.008, so gains
under about 0.015 will not show.

**Read rule.** As in 001: more than two standard errors of utility above the
comparator, and the win rate not more than two below. Comparisons: `wide` and
`plans` against `strong`, then `plans` against `wide`.

**Decision.** The best passing arm becomes the player and is run once on the
test panel. If neither passes, `strong` stays and goes to the test panel: more
search of this kind has stopped paying, and the rollouts' own quality is the
next thing to work on.


## Result (2026-12-28)

400 fights each, no errors. Per-fight results are in `results.jsonl`; `strong`
is in 001's.

| player | win rate | utility | HP change when it wins | utility against `strong` (se) | one thread, s a fight |
|---|---|---|---|---|---|
| `strong` | 77.0% | 0.689 | -14.7 | | 30 |
| `wide` | 76.8% | 0.690 | -14.0 | +0.001 (0.008) | 79 |
| `plans` | 77.0% | 0.695 | -13.6 | +0.006 (0.009) | 85 |

`plans` against `wide`: +0.005 (0.008), win rate +0.2 points (1.0).

**Null, both arms.** Two and a half times the compute of `strong` bought no
gain this panel can see, whether spent on more worlds or on whole turns. The
two arms cost about the same as each other, but more than the 45 s planned: the
fights used for calibration were shorter than the panel's.

`strong` stays the player and goes to the test panel (004). By the decision
above, more search of this kind has stopped paying. The option stays in the
engine, off by default.

**Correction, later the same day.** The engine did not recognise a planned end
of turn when it had another number in the new hand (it looked for `end`, the
key is `END_TURN`). The network then played on from there, in the playouts and
in the real fight alike. On 10 of the panel's fights this hit 802 of 7,730
planned turn endings (10%), and with the fix 9 of the 10 fights end the same
and one ends 0.015 higher. The `plans` arm is being rerun in full with the fix
(`plans-fixed`), under the same read rule, before its null is trusted.
