#!/usr/bin/env python3
"""
start_combat.py — jump straight into a custom combat encounter via the JSON protocol,
bypassing the map/Neow entirely.

Usage:
    python3 start_combat.py --encounter SHRINKER_BEETLE_WEAK
    python3 start_combat.py --encounter BYRDONIS_ELITE --character Silent --hp 60 \
        --deck STRIKE,STRIKE,DEFEND,DEFEND,SURVIVOR
    python3 start_combat.py --encounter SOUL_FYSH_BOSS --relics BURNING_BLOOD,ANCHOR --auto

Encounter ids follow the pattern <NAME>_WEAK / _NORMAL / _ELITE / _BOSS — see
localization_eng/encounters.json for the full list.
"""

import argparse
import json
import os
import subprocess
import sys

REPO_PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sts2-cli-bot", "python")
sys.path.insert(0, REPO_PYTHON_DIR)
from play import DOTNET, PROJECT, ensure_setup  # reuse existing DLL/build setup


def read(proc):
    while True:
        line = proc.stdout.readline().strip()
        if not line:
            raise RuntimeError("Game process exited unexpectedly:\n" + proc.stderr.read())
        if line.startswith("{"):
            return json.loads(line)


def send(proc, cmd):
    proc.stdin.write(json.dumps(cmd) + "\n")
    proc.stdin.flush()
    return read(proc)


def skip_neow(proc, state):
    """Clear Neow's event/rewards until the run is ready to accept enter_room."""
    for _ in range(20):
        dec = state.get("decision", "")
        if dec in ("map_select", "combat_play"):
            return state
        if dec == "event_choice":
            opts = [o for o in state["options"] if not o.get("is_locked")]
            state = send(proc, {"cmd": "action", "action": "choose_option",
                                 "args": {"option_index": opts[0]["index"]}})
        elif dec == "card_reward":
            state = send(proc, {"cmd": "action", "action": "skip_card_reward"})
        elif dec == "bundle_select":
            state = send(proc, {"cmd": "action", "action": "select_bundle",
                                 "args": {"bundle_index": 0}})
        elif dec == "card_select":
            if state.get("min_select", 0) == 0:
                state = send(proc, {"cmd": "action", "action": "skip_select"})
            else:
                state = send(proc, {"cmd": "action", "action": "select_cards",
                                     "args": {"indices": "0"}})
        else:
            state = send(proc, {"cmd": "action", "action": "proceed"})
    return state


def print_state(state):
    dec = state.get("decision")
    if dec == "combat_play":
        print(f"\n-- Round {state.get('round')}  energy {state['energy']}/{state['max_energy']} --")
        for e in state.get("enemies", []):
            intent = e.get("intent", "")
            print(f"  [{e['index']}] {e['name']}  HP {e['hp']}/{e['max_hp']}  block {e.get('block', 0)}  {intent}")
        for c in state.get("hand", []):
            mark = "" if c.get("can_play") else "  (can't play)"
            print(f"  {c['index']}: {c['name']} (cost {c['cost']}){mark}")
    elif dec == "game_over":
        print(f"\n{'VICTORY' if state.get('win') else 'DEFEAT'}")
    elif state.get("type") == "error":
        print(f"ERROR: {state.get('message')}")
    else:
        print(json.dumps(state, indent=2, ensure_ascii=False))


def auto_step(proc, state):
    """Play the first playable card, or end turn."""
    hand = state.get("hand", [])
    energy = state.get("energy", 0)
    playable = [c for c in hand if c.get("can_play") and c.get("cost", 99) <= energy]
    if playable:
        card = playable[0]
        args = {"card_index": card["index"]}
        if card.get("target_type") == "AnyEnemy":
            enemies = state.get("enemies", [])
            if enemies:
                args["target_index"] = enemies[0]["index"]
        return send(proc, {"cmd": "action", "action": "play_card", "args": args})
    return send(proc, {"cmd": "action", "action": "end_turn"})


def interactive_step(proc, state):
    raw = input("> ").strip()
    if raw in ("q", "quit"):
        return None
    if raw in ("e", "end"):
        return send(proc, {"cmd": "action", "action": "end_turn"})
    if raw.startswith("p") and raw[1:].isdigit():
        return send(proc, {"cmd": "action", "action": "use_potion",
                            "args": {"potion_index": int(raw[1:])}})
    if raw.isdigit():
        card_index = int(raw)
        card = next((c for c in state.get("hand", []) if c["index"] == card_index), None)
        args = {"card_index": card_index}
        enemies = state.get("enemies", [])
        if card and card.get("target_type") == "AnyEnemy" and len(enemies) > 1:
            t = input(f"  target (0-{len(enemies) - 1}): ").strip()
            args["target_index"] = int(t)
        return send(proc, {"cmd": "action", "action": "play_card", "args": args})
    print("  commands: <card index> / e (end turn) / p<N> (potion) / q (quit)")
    return state


def main():
    parser = argparse.ArgumentParser(description="Start a custom combat encounter directly")
    parser.add_argument("--encounter", default="SHRINKER_BEETLE_WEAK",
                         help="Encounter id, e.g. BYRDONIS_ELITE (see localization_eng/encounters.json)")
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--seed", default="combat_test")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--hp", type=int, help="Override current HP")
    parser.add_argument("--max-hp", type=int, dest="max_hp", help="Override max HP")
    parser.add_argument("--gold", type=int, help="Override gold")
    parser.add_argument("--relics", help="Comma-separated relic ids, replaces starting relics")
    parser.add_argument("--deck", help="Comma-separated card ids, replaces starting deck")
    parser.add_argument("--potions", help="Comma-separated potion ids, replaces starting potions")
    parser.add_argument("--auto", action="store_true", help="Auto-play instead of prompting for input")
    args = parser.parse_args()

    ensure_setup()
    proc = subprocess.Popen(
        [DOTNET, "run", "--no-build", "--project", PROJECT],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=os.environ.copy(),
    )

    try:
        ready = read(proc)
        if ready.get("type") != "ready":
            print(f"Failed to start simulator: {ready}")
            return

        state = send(proc, {"cmd": "start_run", "character": args.character, "seed": args.seed,
                             "ascension": args.ascension, "lang": args.lang})
        state = skip_neow(proc, state)

        overrides = {}
        if args.hp is not None:
            overrides["hp"] = args.hp
        if args.max_hp is not None:
            overrides["max_hp"] = args.max_hp
        if args.gold is not None:
            overrides["gold"] = args.gold
        if args.relics:
            overrides["relics"] = args.relics.split(",")
        if args.deck:
            overrides["deck"] = args.deck.split(",")
        if args.potions:
            overrides["potions"] = args.potions.split(",")
        if overrides:
            state = send(proc, {"cmd": "set_player", **overrides})
            if state.get("type") == "error":
                print(f"set_player error: {state.get('message')}")
                return

        state = send(proc, {"cmd": "enter_room", "type": "combat", "encounter": args.encounter})
        if state.get("type") == "error":
            print(f"enter_room error: {state.get('message')}")
            return
        print_state(state)

        while state.get("decision") == "combat_play":
            state = auto_step(proc, state) if args.auto else interactive_step(proc, state)
            if state is None:
                break
            print_state(state)

    finally:
        try:
            proc.stdin.write('{"cmd":"quit"}\n')
            proc.stdin.flush()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
