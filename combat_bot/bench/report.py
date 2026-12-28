"""Compare the configurations of a `combat-bot bench` file, fight by fight.

    report.py FILE.jsonl [--base NAME] [--by room|act|suite]

Every configuration played the same fights in the same worlds, so the
difference to the base configuration is taken per fight and averaged. The
standard error is over fights (repeated worlds of a fight are averaged first).
"""

import argparse
import collections
import json
import math
import re


def mean(v):
    return sum(v) / len(v)


def se(v):
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--base")
    ap.add_argument("--by", choices=["room", "act", "suite"])
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.file)]
    bad = [r for r in rows if "error" in r]
    if bad:
        print(f"{len(bad)} errors: {collections.Counter(r['error'][:80] for r in bad).most_common(5)}")
    lost = {(r["id"], r["world"]) for r in bad}
    by: dict = collections.defaultdict(dict)
    for r in rows:
        if (r["id"], r["world"]) not in lost:
            by[r["config"]][(r["id"], r["world"])] = r
    base = a.base or rows[0]["config"]
    common = set.intersection(*(set(v) for v in by.values()))

    def group(r):
        if a.by == "suite":
            return re.match(r"[a-z]+", r["id"])[0]
        return r[a.by] if a.by else "all"

    for g in sorted({group(by[base][k]) for k in common}, key=str):
        keys = [k for k in common if group(by[base][k]) == g]
        print(f"\n{g}: {len({k[0] for k in keys})} fights, {len(keys)} plays each")
        print(f"{'config':>14} {'win %':>7} {'utility':>8} {'HP change if won':>17} {'vs base: win % (se)':>21} {'utility (se)':>17} {'s/fight':>8} {'flips':>6}")
        for c, v in by.items():
            rs = [v[k] for k in keys]
            won = [r["end"]["hp_delta"] for r in rs if r["end"]["won"]]
            d = {}
            for f in ("won", "utility"):
                per = collections.defaultdict(list)
                for k in keys:
                    per[k[0]].append(float(v[k]["end"][f]) - float(by[base][k]["end"][f]))
                m = [mean(x) for x in per.values()]
                d[f] = (mean(m), se(m))
            print(f"{c:>14} {100 * mean([r['end']['won'] for r in rs]):7.1f} {mean([r['end']['utility'] for r in rs]):8.3f} {mean(won) if won else float('nan'):17.1f}"
                  f" {100 * d['won'][0]:+13.1f} ({100 * d['won'][1]:.1f}) {d['utility'][0]:+10.3f} ({d['utility'][1]:.3f}) {mean([r['s'] for r in rs]):8.1f} {mean([r['stats']['flips'] for r in rs]):6.1f}")


if __name__ == "__main__":
    main()
