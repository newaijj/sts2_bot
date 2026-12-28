#!/bin/bash
# Search fights and keep the training rows, in resumable chunks of 500 fights.
#   bench/generate.sh OUT_DIR FIRST_INDEX CHUNKS WEIGHTS [THREADS]
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 first=$2 chunks=$3 w=$4 threads=${5:-6}
py=third_party/spire-mentor/sts2-pycli/.venv/bin/python
mkdir -p "$out"
[ -f "$out/combat-bot" ] || cp engine/target/release/combat-bot "$out/combat-bot"
for ((i = 0; i < chunks; i++)); do
  n=$((first + i * 500))
  [ -f "$out/$n.bin" ] && continue
  "$py" bench/make_scenarios.py "$out/$n.fights.jsonl" --start $n --n 500 > /dev/null
  "$out/combat-bot" bench "$w" "$out/$n.jsonl" --scenarios "$out/$n.fights.jsonl" --threads "$threads" --dump "$out/$n.bin.part" --config 'search={}' > "$out/$n.log" 2>&1
  mv "$out/$n.bin.part" "$out/$n.bin"
  echo "$(date +%H:%M) $n done"
done
