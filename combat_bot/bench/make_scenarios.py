"""Write fights with arbitrary decks as JSON lines (`fight::Scenario`).

    make_scenarios.py OUT.jsonl --start 0 --n 400 [--character Ironclad]

Half are "drifted" decks: the starting deck with random removals, additions
and upgrades, sized like a real run's at that act. Half are "wild" decks drawn
from the whole card pool. Relics, potions, HP and gold are random too, and
every encounter of the three acts can come up. Deterministic per index, so
ranges of `--start` give separate development and test panels.

Drifted decks of the other characters carry the relic their deck is built
around (Cracked Core, Bound Phylactery ...). Ironclad's do not carry Burning
Blood, which only heals after the fight.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

UP = Path(__file__).resolve().parent.parent / "third_party/spire-mentor"
sys.path.insert(0, str(UP / "sts2-pycli/python"))
import parity_fuzz_scenario as pf  # noqa: E402

GAME = "v0.115.0"


def basics(name: str, strikes: int, defends: int, *rest: str) -> list[str]:
    return [f"STRIKE_{name}"] * strikes + [f"DEFEND_{name}"] * defends + list(rest)


STARTERS = {
    "Ironclad": basics("IRONCLAD", 5, 4, "BASH"),
    "Silent": basics("SILENT", 5, 5, "NEUTRALIZE", "SURVIVOR"),
    "Defect": basics("DEFECT", 4, 4, "ZAP", "DUALCAST"),
    "Regent": basics("REGENT", 4, 4, "FALLING_STAR", "VENERATE"),
    "Necrobinder": basics("NECROBINDER", 4, 4, "BODYGUARD", "UNLEASH"),
    "Fool": basics("FOOL", 5, 4, "FOOLISH_SHOT"),
}
STARTER_RELIC = {"Silent": "RING_OF_THE_SNAKE", "Defect": "CRACKED_CORE", "Regent": "DIVINE_RIGHT",
                 "Necrobinder": "BOUND_PHYLACTERY", "Fool": "SONG_BOW"}
FILES = {1: ["act1_overgrowth", "act1_underdocks"], 2: ["act2_hive"], 3: ["act3_glory"]}


def encounters() -> dict[tuple[int, str], list[str]]:
    out: dict[tuple[int, str], list[str]] = {}
    for act, files in FILES.items():
        for f in files:
            src = (UP / f"sts2-rs/crates/sts2-content/src/encounters/{f}.rs").read_text()
            for i in re.findall(r'\bid: "([A-Z0-9_]+)"', src):
                room = "elite" if i.endswith("_ELITE") else "boss" if i.endswith("_BOSS") else "monster"
                out.setdefault((act, room), []).append(i)
    return out


def make(i: int, character: str, enc: dict, cards: list[str], relics: list[str], potions: list[str]) -> dict:
    r = random.Random(f"combat-bot:{character}:{i}")
    act = r.choice([1, 2, 3])
    room = r.choices(["monster", "elite", "boss"], [5, 3, 3])[0]
    up = [0.15, 0.35, 0.5][act - 1]
    wild = r.random() < 0.5
    if wild:
        deck = [r.choice(cards) for _ in range(r.randint(8, 28))]
    else:
        deck = list(STARTERS[character])
        r.shuffle(deck)
        deck = deck[r.randint(0, [3, 6, 9][act - 1]):] + [r.choice(cards) for _ in range(r.randint(*[(2, 8), (7, 16), (12, 24)][act - 1]))]
        deck.append("ASCENDERS_BANE")
    deck = [c + "+1" if c != "ASCENDERS_BANE" and r.random() < up else c for c in deck]
    max_hp = r.randint(60, 100)
    fixed = [] if wild or character not in STARTER_RELIC else [STARTER_RELIC[character]]
    lo, hi = [(2, 14), (18, 31), (35, 47)][act - 1]
    scenario = {
        "id": ("" if character == "Ironclad" else character.lower() + "-") + f"{'wild' if wild else 'drift'}{i}", "seed": 1_000_000 + i, "character": character,
        "act": act, "floor": hi if room == "boss" else r.randint(lo, hi - 1),
        "encounter": r.choice(enc[(act, room)]), "room": room, "deck": deck,
        "relics": r.sample(relics, r.randint(*[(1, 5), (4, 10), (7, 16)][act - 1])),
        "potions": r.sample(potions, r.choices([0, 1, 2, 3], [3, 3, 2, 1])[0]),
        "hp": max(8, round(max_hp * r.uniform(0.35, 1.0))), "max_hp": max_hp, "gold": r.randint(0, 400),
    }
    scenario["relics"] = fixed + [x for x in scenario["relics"] if x not in fixed]
    return scenario


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--character", default="Ironclad")
    a = ap.parse_args()
    args = (encounters(), pf._v2_card_pool(a.character, GAME), pf.loadout_relics(GAME), pf.loadout_potions(a.character, GAME))
    with open(a.out, "w") as f:
        for i in range(a.start, a.start + a.n):
            f.write(json.dumps(make(i, a.character, *args)) + "\n")


if __name__ == "__main__":
    main()
