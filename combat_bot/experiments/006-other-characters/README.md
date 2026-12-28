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

**Decision.** Where it helps, `strong` is that character's player. The Fool is
the first place to try training, whatever comes out, since the network has never
seen its cards.
