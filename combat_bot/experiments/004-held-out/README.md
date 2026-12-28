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
