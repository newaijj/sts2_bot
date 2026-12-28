# Combat bot

Plays Slay the Spire 2 combat for any deck and set-up, using only what a player
can see. Ironclad at Ascension 10 comes first. Everything runs on this Mac.

It builds on [Spire Mentor](https://github.com/tfriedel/spire-mentor) (MIT): its
Rust simulator, its published policy network and its idea of checking hesitant
moves by playing the fight out. That code is a submodule and is not modified.

| Path | What |
|---|---|
| `engine/` | Rust: batched network forward (Accelerate), fights from any deck, rollouts, search, `combat-bot` command |
| `bench/` | Random fight generator, development and test panels, paired comparison report |
| `train/` | Fine-tuning on the moves the search found |
| `experiments/` | One folder per experiment: the question and pass rule written first, then the result |
| `runs/` | Large outputs, not in git |

## How a move is chosen

1. The network ranks the legal moves.
2. If it is not sure, the best few moves (and the likeliest potion) are each
   played out to the end of the fight in several resampled worlds. A world
   redraws everything the player cannot see: draw order and all future random
   rolls. The same worlds are used for every move.
3. Weak moves are dropped, the rest get more worlds, and the network's move is
   replaced only by one that beats it by more than the noise.

A fight's end is worth 0 if lost. If won it is worth 1, plus 0.005 for every HP
gained (or minus for HP lost). A potion counts as 10 HP; gold, max HP, stolen
cards and permanent card growth are priced by Spire Mentor's own tables.

## Set-up

```bash
git submodule update --init combat_bot/third_party/spire-mentor
```

Rust 1.99.1 (picked up from `engine/rust-toolchain.toml`):

```bash
cd combat_bot/engine && cargo build --release
```

The Python side uses the submodule's environment (`uv sync` in `sts2-pycli`) and
its published weights (see `weights/README.md` there). Comparing the simulator
with the real game also needs the installed game's files, which are never
committed.

## Commands

Run from `combat_bot/`, with `W` the `.e2ew` network file and `PY` the submodule
environment's Python.

- `engine/target/release/combat-bot check $W 8`: the fast forward against Spire Mentor's, and its speed
- `engine/target/release/combat-bot bench $W OUT.jsonl --scenarios bench/ironclad_dev.jsonl --config 'net={"greedy":true}' --config 'search={}'`
- `python3 bench/report.py OUT.jsonl --by suite`
- `$PY bench/make_scenarios.py OUT.jsonl --start 1000000 --n 1000`: new fights (0 to 399 are the development panel, 100000 to 100399 the test panel)
- `$PY train/train.py runs/NAME ROWS.bin`, with rows from `bench --dump ROWS.bin`

A fight is one JSON object: act, floor, encounter, room, deck, relics, potions,
HP, max HP and gold. See `Scenario` in `engine/src/fight.rs`.
