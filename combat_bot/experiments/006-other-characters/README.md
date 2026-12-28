# 006: does the player carry over to the other characters?

Written 2026-12-28, before the search arm was run. The `net` numbers (Silent
68.1%, Defect 70.6%, Regent 70.6%, Necrobinder 67.5%, The Fool 46.2%) had
already been seen.

**Question.** The network was trained on the first five characters, on a build
from before The Fool existed. Does the search tuned on Ironclad help every
character as it is?

**Arms.** `net` and `strong`, unchanged from 001.

**Panel.** `bench/others_dev.jsonl`: 160 fights for each of Silent, Defect,
Regent, Necrobinder and The Fool, made like the Ironclad panel. Drifted decks
carry the character's starting relic.

**Power.** On Ironclad the gain was 0.061 with a standard error of 0.012 over
400 fights, so about 0.019 over 160: a gain that size should show at about three
standard errors for each character.

**Read rule, per character.** The search helps if utility is more than two
standard errors above `net`'s and the win rate is not lower. Pooled over all
800, the same.

**Decision.** Where it helps, `strong` is that character's player.

**Change before the run.** Upstream also publishes a network trained on The Fool
on v0.115.0 (`fool-v0115`, MIT). Without search it wins 60.0% of The Fool's 160
fights against 46.2% for ours (utility +0.127, se 0.024), so both arms use it
for The Fool. The other four keep `allchar`.


## Result (2026-12-28)

160 fights for each character, no errors. Per-fight results are in
`results.jsonl`.

| character | `net` wins | `strong` wins | win rate gain (se) | utility gain (se) |
|---|---|---|---|---|
| Silent | 68.1% | 75.0% | +6.9 points (2.0) | +0.069 (0.015) |
| Defect | 70.6% | 72.5% | +1.9 (1.9) | +0.033 (0.015) |
| Regent | 70.6% | 78.1% | +7.5 (2.3) | +0.077 (0.017) |
| Necrobinder | 67.5% | 71.9% | +4.4 (2.4) | +0.071 (0.022) |
| The Fool (own network) | 60.0% | 63.7% | +3.8 (2.2) | +0.045 (0.017) |
| all | 67.4% | 72.2% | +4.9 (1.0) | +0.059 (0.008) |

The rule is met for every character, for Defect only just (2.2 standard errors
of utility). `strong` is the player for all six, unchanged. Nothing about the
search was tuned on these fights; only the choice of The Fool's network was made
on them. A fight takes 40 to 60 s on one thread here, measured while other work
was running.
