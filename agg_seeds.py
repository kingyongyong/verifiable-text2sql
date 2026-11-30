"""Aggregate the multi-seed matrix and redo paired significance tests.

Groups produced by queue_infer.sh:
  A_sqlsft_s{S}    SQL SFT, no repair
  B_sqlrep_s{S}    SQL SFT + 2-round repair
  D_irl4con_s{S}   IR + L4 constrained decoding, no repair
  E_irl4rep_s{S}   IR + L4 + 2-round repair

Reports the seed mean/sd for each group, then paired McNemar + bootstrap
for the comparisons that matter, computed per seed and pooled.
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
SEEDS = [42, 1337, 2024]
GROUPS = ["A_sqlsft", "B_sqlrep", "D_irl4con", "E_irl4rep"]


def load(tag):
    p = Path(OUT, "report_%s.detail.json" % tag)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def okvec(recs):
    """1/0 per scored row; None for gold_broken rows (dropped)."""
    return [None if r["category"] == "gold_broken"
            else int(r["category"] == "ok") for r in recs]


def acc(v):
    s = [x for x in v if x is not None]
    return sum(s) / len(s) * 100 if s else float("nan")


def mcnemar(b, c):
    """Exact binomial two-sided test; falls back to the chi-square
    approximation when 2**n overflows a float (large n)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
        return min(1.0, 2.0 * tail)
    chi = (abs(b - c) - 1.0) ** 2 / n
    return math.erfc(math.sqrt(chi / 2.0))


def boot(pairs, iters=10000):
    n = len(pairs)
    if n == 0:
        return (float("nan"), float("nan"))
    d = []
    for _ in range(iters):
        s = 0
        for _ in range(n):
            x, y = pairs[random.randrange(n)]
            s += y - x
        d.append(s / n * 100)
    d.sort()
    return d[int(iters * 0.025)], d[int(iters * 0.975)]


def paired(v1, v2, label, quiet=False):
    pairs = [(a, b) for a, b in zip(v1, v2) if a is not None and b is not None]
    if not pairs:
        return None
    n = len(pairs)
    b = sum(1 for x, y in pairs if x == 1 and y == 0)
    c = sum(1 for x, y in pairs if x == 0 and y == 1)
    diff = (c - b) / n * 100
    p = mcnemar(b, c)
    lo, hi = boot(pairs)
    if not quiet:
        print("  %-34s N=%d  diff=%+.2f  b/c=%d/%d  p=%.4f  CI[%+.2f,%+.2f] %s"
              % (label, n, diff, b, c, p, lo, hi,
                 "SIG" if p < 0.05 else ""))
    return {"n": n, "diff": diff, "b": b, "c": c, "p": p, "lo": lo, "hi": hi}


def sd(xs):
    if len(xs) < 2:
        return float("nan")
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true",
                    help="also compare against the pre-rerun report_b/d_l4v3")
    args = ap.parse_args()

    data = {}
    print("=" * 78)
    print("[1] availability")
    print("=" * 78)
    for g in GROUPS:
        for s in SEEDS:
            tag = "%s_s%d" % (g, s)
            r = load(tag)
            data[(g, s)] = r
            print("  %-20s %s" % (tag, "OK n=%d" % len(r) if r else "MISSING"))

    print()
    print("=" * 78)
    print("[2] EX by group and seed  (denominator excludes gold_broken)")
    print("=" * 78)
    print("  %-12s %8s %8s %8s | %8s %8s" %
          ("group", "s42", "s1337", "s2024", "mean", "sd"))
    # 公共分母：任一报告判 gold_broken 的行一律剔除。个别 gold 在部分运行中
    # 偶发执行成功（A 组 s42/s2024 为 1533 条），若各用自身分母，表 3 的
    # 均值会与配对检验（天然只用双方都计分的行）差出 0.03 个百分点。
    broken = {i for r in data.values() if r
              for i, x in enumerate(r) if x["category"] == "gold_broken"}
    accs = {}
    for g in GROUPS:
        row = []
        for s in SEEDS:
            r = data[(g, s)]
            row.append(acc([None if i in broken else v
                            for i, v in enumerate(okvec(r))])
                       if r else float("nan"))
        accs[g] = row
        good = [x for x in row if x == x]
        print("  %-12s %7.2f%% %7.2f%% %7.2f%% | %7.2f%% %7.3f" %
              (g, row[0], row[1], row[2],
               sum(good) / len(good) if good else float("nan"), sd(good)))

    print()
    print("=" * 78)
    print("[3] structural guarantees (E group, mean over seeds)")
    print("=" * 78)
    keys = ["parse_error", "noncanonical", "compile_error", "col_not_exist",
            "col_wrong_table", "static_invalid", "exec_error", "empty_result"]
    for g in ("B_sqlrep", "E_irl4rep"):
        agg = Counter()
        tot = 0
        for s in SEEDS:
            r = data[(g, s)]
            if not r:
                continue
            n = sum(1 for x in r if x["category"] != "gold_broken")
            tot += n
            agg.update(Counter(x["category"] for x in r))
        if not tot:
            continue
        print("  %-12s %s" % (g, "  ".join(
            "%s=%.2f%%" % (k, agg.get(k, 0) / tot * 100) for k in keys)))

    print()
    print("=" * 78)
    print("[4] paired tests, per seed")
    print("=" * 78)
    comps = [("B_sqlrep", "E_irl4rep", "MAIN E-IR-L4-rep vs B-SQL-rep"),
             ("A_sqlsft", "D_irl4con", "no-repair D vs A"),
             ("A_sqlsft", "B_sqlrep", "repair gain, SQL side"),
             ("D_irl4con", "E_irl4rep", "repair gain, IR side")]
    for g1, g2, lab in comps:
        print(" %s" % lab)
        for s in SEEDS:
            r1, r2 = data[(g1, s)], data[(g2, s)]
            if not r1 or not r2:
                continue
            paired(okvec(r1), okvec(r2), "seed %d" % s)
        print()

    print("=" * 78)
    print("[4b] cross-seed paired t-test (seed = repeated measure, df=2)")
    print("=" * 78)
    from scipy import stats
    for g1, g2, lab in comps:
        d = [y - x for x, y in zip(accs[g1], accs[g2])]
        if any(v != v for v in d):
            continue
        t = stats.ttest_rel(accs[g2], accs[g1])
        half = stats.t.ppf(0.975, len(d) - 1) * sd(d) / math.sqrt(len(d))
        m = sum(d) / len(d)
        print("  %-34s diff=%+.2f  t=%+.2f  p=%.3f  95%%CI[%+.2f,%+.2f]"
              % (lab, m, t.statistic, t.pvalue, m - half, m + half))
    print()

    print("=" * 78)
    print("[5] pooled across seeds (3x1532 paired rows)")
    print("=" * 78)
    for g1, g2, lab in comps:
        v1, v2 = [], []
        for s in SEEDS:
            r1, r2 = data[(g1, s)], data[(g2, s)]
            if r1 and r2:
                v1 += okvec(r1)
                v2 += okvec(r2)
        paired(v1, v2, lab)
    print("  NOTE: pooling triples N but the three seeds share the same 1532")
    print("        questions, so rows are not independent. Treat the pooled")
    print("        CI as indicative; the per-seed CIs are the honest ones.")

    print()
    print("=" * 78)
    print("[6] difficulty, pooled")
    print("=" * 78)
    for lv in ("simple", "moderate", "challenging"):
        v1, v2 = [], []
        for s in SEEDS:
            r1, r2 = data[("B_sqlrep", s)], data[("E_irl4rep", s)]
            if not r1 or not r2:
                continue
            for a, b in zip(r1, r2):
                if a.get("difficulty") != lv:
                    continue
                v1.append(None if a["category"] == "gold_broken"
                          else int(a["category"] == "ok"))
                v2.append(None if b["category"] == "gold_broken"
                          else int(b["category"] == "ok"))
        paired(v1, v2, lv)

    if args.legacy:
        print()
        print("=" * 78)
        print("[7] legacy (pre-rerun) reports for reference")
        print("=" * 78)
        for tag in ("b", "d_l4v3", "c_l4"):
            r = load(tag)
            if r:
                print("  report_%-8s EX=%.2f%%" % (tag, acc(okvec(r))))


if __name__ == "__main__":
    main()
