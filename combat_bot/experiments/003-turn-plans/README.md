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
