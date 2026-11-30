"""Generic paired comparison between eval_harness reports.

  python cmp_reports.py --tags SP_A_sqlsft SP_B_sqlrep SP_C_irraw \
      SP_D_irl4con SP_E_irl4rep \
      --pairs SP_C_irraw:SP_D_irl4con SP_B_sqlrep:SP_E_irl4rep
"""
import argparse
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

random.seed(0)
OUT = os.environ.get("OUT", ".")


def load(tag):
    p = Path(OUT, "report_%s.detail.json" % tag)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def okvec(recs):
    return [None if r["category"] == "gold_broken"
            else int(r["category"] == "ok") for r in recs]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        return min(1.0, 2.0 * sum(math.comb(n, i)
                                  for i in range(k + 1)) / (2.0 ** n))
    chi = (abs(b - c) - 1.0) ** 2 / n
    return math.erfc(math.sqrt(chi / 2.0))


def boot(pairs, iters=10000):
    n = len(pairs)
    d = []
    for _ in range(iters):
        s = 0
        for _ in range(n):
            x, y = pairs[random.randrange(n)]
            s += y - x
        d.append(s / n * 100)
    d.sort()
    return d[int(iters * .025)], d[int(iters * .975)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--cats", nargs="*",
                    default=["parse_error", "noncanonical", "compile_error",
                             "col_not_exist", "col_wrong_table",
                             "static_invalid", "exec_error", "empty_result"])
    args = ap.parse_args()

    data = {t: load(t) for t in args.tags}

    print("=" * 78)
    print("EX")
    print("=" * 78)
    for t in args.tags:
        r = data[t]
        if not r:
            print("  %-18s MISSING" % t)
            continue
        v = [x for x in okvec(r) if x is not None]
        print("  %-18s EX=%6.2f%%  (%d/%d)"
              % (t, sum(v) / len(v) * 100, sum(v), len(v)))

    print()
    print("=" * 78)
    print("error categories (%)")
    print("=" * 78)
    hdr = "  %-18s" % "group" + "".join("%14s" % c[:13] for c in args.cats)
    print(hdr)
    for t in args.tags:
        r = data[t]
        if not r:
            continue
        n = sum(1 for x in r if x["category"] != "gold_broken")
        c = Counter(x["category"] for x in r)
        print("  %-18s" % t + "".join("%13.2f " % (c.get(k, 0) / n * 100)
                                      for k in args.cats))

    if args.pairs:
        print()
        print("=" * 78)
        print("paired tests")
        print("=" * 78)
        for spec in args.pairs:
            a, b = spec.split(":")
            ra, rb = data.get(a), data.get(b)
            if not ra or not rb or len(ra) != len(rb):
                print("  %s -> %s : unavailable or length mismatch" % (a, b))
                continue
            pairs = [(x, y) for x, y in zip(okvec(ra), okvec(rb))
                     if x is not None and y is not None]
            n = len(pairs)
            bb = sum(1 for x, y in pairs if x == 1 and y == 0)
            cc = sum(1 for x, y in pairs if x == 0 and y == 1)
            lo, hi = boot(pairs)
            p = mcnemar(bb, cc)
            print("  %-22s -> %-22s N=%d" % (a, b, n))
            print("      diff=%+.2f  b/c=%d/%d  p=%.4g  CI[%+.2f,%+.2f] %s"
                  % ((cc - bb) / n * 100, bb, cc, p, lo, hi,
                     "SIG" if p < 0.05 else ""))


if __name__ == "__main__":
    main()
