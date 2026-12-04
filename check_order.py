"""
check_ordering.py - compare the ordering decisions of every series, to spot the
ones that differ from the others (same protocol -> same navigator trigger and
same acquisition order are expected everywhere).

    python check_ordering.py /path/to/ordered            # folder written by order_paired_slices.py --root

Prints one line per series: navigator trigger, fixed-plane decision, position
dependence of each trigger group, chosen order and the order test scores, and
marks with "<-- differs" every value that is not the majority value.
"""

import glob
import json
import os
import sys
from collections import Counter


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*_slots.json"))):
        s = json.load(open(path))
        if s.get("mode", "navigator") != "navigator":
            continue
        stats = s.get("role_stats", {})
        rows.append({
            "series": os.path.relpath(path, root)[: -len("_slots.json")],
            "nav": s.get("nav_trigger_ms"), "fixed": s.get("navigator_fixed"),
            "order": s.get("order"), "reversed": s.get("reversed"),
            "sweeps": s.get("n_sweeps"), "positions": s.get("n_positions"),
            "slot_s": round(s.get("slot_duration_s", 0), 3),
            "pos_dep": {k: round(v.get("position_dependence", float("nan")), 2) for k, v in stats.items()},
            "scores": {k: round(v, 2) for k, v in (s.get("order_scores") or {}).items()},
        })
    if not rows:
        raise SystemExit(f"no *_slots.json under {root}/<patient>/")
    major = {k: Counter(str(r[k]) for r in rows).most_common(1)[0][0] for k in ("nav", "order", "fixed")}
    print(f"majority: navigator trigger {major['nav']} ms, order {major['order']}, fixed plane {major['fixed']}\n")
    n_bad = 0
    for r in rows:
        flags = [k for k in ("order", "fixed") if str(r[k]) != major[k]]
        try:                                   # 295 / 297 / 298 ms is timing jitter, not a different role
            if abs(float(r["nav"]) - float(major["nav"])) > 10:
                flags.insert(0, "nav")
        except (TypeError, ValueError):
            flags.insert(0, "nav")
        if any(v != v for v in r["scores"].values()):   # NaN scores: no usable navigator state
            flags.append("order test failed (NaN)")
        n_bad += bool(flags)
        mark = "   <-- differs: " + ", ".join(flags) if flags else ""
        best = sorted(r["scores"].items(), key=lambda kv: -kv[1])[:3]
        print(f"{r['series']:45s} nav {r['nav']} ms | fixed {r['fixed']} | order {r['order']}"
              f"{' (rev)' if r['reversed'] else ''} | {r['sweeps']}x{r['positions']} slot {r['slot_s']} s"
              f" | position dependence {r['pos_dep']} | top orders {best}{mark}")
    print(f"\n{n_bad}/{len(rows)} series differ from the majority")


if __name__ == "__main__":
    main()