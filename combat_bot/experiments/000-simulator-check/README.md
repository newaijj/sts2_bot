# 000: does the simulator match the installed game?

Run 2026-12-28 with Spire Mentor's comparison tools. They drive the simulator
and the game's own code (v0.115.0, copied from the installed game) with the same
random moves and compare the state after every step.

| Check | Result |
|---|---|
| 500 random Ironclad fights: full card pool, random relics, potions and encounters, up to 30 turns (`parity_audit.py --sweep v2 --tier quick --axes fuzz --max-turns 30`) | 500 match |
| 60 whole Ascension 10 runs with random decks, full combat state compared (`act23_state_parity.py --ascension 10 --random-loadout --full-state --start 6000`); 46 reached Act 2 and 37 reached Act 3 | combat state matches in 56; 4 stop inside a fight, see below |

**The 4 in-fight stops** (seeds 6030, 6041, 6044, 6046) have one cause. The
comparison host threw `No selection screen prompt` for The Fool's cards Ki Chant
or Wah Ki, because this set-up lacks v0.115.0's text files. That is a gap in the
comparison, not a rule difference, but those two cards stay unchecked.

**Outside fights,** 9 runs differ after combat (the simulator shows an event
where the host is back on the map). Not investigated: this bot only plays
fights.

**Limits.** The fight check runs at Ascension 0, and only the whole runs are at
Ascension 10. Random moves rarely reach unusual card combinations.
