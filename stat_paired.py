import json, os, math, random
from collections import Counter
from pathlib import Path

O = os.environ["OUT"]
random.seed(0)

def load(tag):
    r = json.load(open(O + "/report_%s.detail.json" % tag))
    return r

def binom_two_sided(b, c):
    """exact McNemar: P(|X-n/2| >= |b-n/2|), X~Bin(n,0.5)"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)

def boot_ci(pairs, iters=10000):
    n = len(pairs)
    diffs = []
    idx = range(n)
    for _ in range(iters):
        s = [pairs[random.randrange(n)] for _ in idx]
        diffs.append(sum(y - x for x, y in s) / n * 100)
    diffs.sort()
    return diffs[int(iters * 0.025)], diffs[int(iters * 0.975)]

def compare(t1, t2, label, subset=None):
    r1, r2 = load(t1), load(t2)
    assert len(r1) == len(r2)
    mis = sum(1 for x, y in zip(r1, r2)
              if x["gold_sql"] != y["gold_sql"] or x["db_id"] != y["db_id"])
    pairs = []
    for x, y in zip(r1, r2):
        if x["category"] == "gold_broken" or y["category"] == "gold_broken":
            continue
        if subset and x.get("difficulty") != subset:
            continue
        pairs.append((1 if x["category"] == "ok" else 0,
                      1 if y["category"] == "ok" else 0))
    n = len(pairs)
    a1 = sum(p[0] for p in pairs) / n * 100
    a2 = sum(p[1] for p in pairs) / n * 100
    b = sum(1 for x, y in pairs if x == 1 and y == 0)
    c = sum(1 for x, y in pairs if x == 0 and y == 1)
    p = binom_two_sided(b, c)
    lo, hi = boot_ci(pairs)
    print("-" * 74)
    print("%s   [%s]" % (label, subset or "ALL"))
    print("  align mismatch rows : %d" % mis)
    print("  N=%d   %s=%.2f%%   %s=%.2f%%   diff=%+.2f" % (n, t1, a1, t2, a2, a2 - a1))
    print("  discordant: b(%s only)=%d   c(%s only)=%d" % (t1, b, t2, c))
    print("  McNemar exact p = %.4f   %s" %
          (p, "SIGNIFICANT" if p < 0.05 else "not significant"))
    print("  paired bootstrap 95%% CI of diff = [%+.2f, %+.2f]" % (lo, hi))
    print("  TOST margin needed for equivalence = +-%.2f pts" % max(abs(lo), abs(hi)))

print("=" * 74)
print("P0 paired significance tests  (denominator excludes gold_broken)")
print("=" * 74)
compare("b", "d_l4v3", "MAIN: D-L4 vs B  (core claim: zero accuracy loss)")
compare("c_l4", "d_l4v3", "constraint net effect: D-L4 vs C-L4  (+1.24 claimed)")
compare("b", "c_l4", "IR cost without constraint: C-L4 vs B")
compare("a", "b", "repair layer: B vs A  (+0.59 claimed)")
for lv in ["simple", "moderate", "challenging"]:
    compare("b", "d_l4v3", "by difficulty: D-L4 vs B", subset=lv)

print("=" * 74)
print("difficulty counts (scored)")
r = load("b")
print(dict(Counter(x.get("difficulty") for x in r if x["category"] != "gold_broken")))
