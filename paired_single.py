"""
单次运行之间的配对比较与成本统计 (paired_single.py)
=================================================

复现论文中不属于三种子网格的数字:
  · C−A、D−C 等单次运行之间的配对比较(精确 McNemar + 配对 bootstrap 95% 区间)
  · 表 7 的输出 token 中位数与 P50/P95 延迟

分母口径与 agg_seeds.py 一致:任一参与比较的报告判 gold_broken 的样本一律剔除;
--common 指定的报告(如 BIRD 三种子的 12 次运行)也参与剔除,保证与汇总表同分母。
差值记为 Y−X;b 为仅 X 正确的样本数,c 为仅 Y 正确的样本数(论文对比较 Y−X 的记法)。

用法:
  OUT=results/reports python paired_single.py \\
      --pair A_sqlsft_s42 C_irraw_s42 --pair C_irraw_s42 D_irl4con_s42 \\
      --pair SP_A_sqlsft SP_C_irraw --grid \\
      --cost A_sqlsft_s42 D_irl4con_s42
"""
import argparse
import json
import math
import os
import random
import statistics
from pathlib import Path

OUT = Path(os.environ.get("OUT", "."))
GRID = ["%s_s%d" % (g, s) for g in ("A_sqlsft", "B_sqlrep", "D_irl4con", "E_irl4rep")
        for s in (42, 1337, 2024)]


def load(tag):
    return json.loads((OUT / ("report_%s.detail.json" % tag)).read_text(encoding="utf-8"))


def mcnemar_exact(b, c):
    """双侧精确 McNemar:P(|X - n/2| >= |b - n/2|), X ~ Bin(n, 0.5)。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def boot_ci(pairs, iters=10000, seed=0):
    rnd = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(iters):
        s = 0
        for _ in range(n):
            x, y = pairs[rnd.randrange(n)]
            s += y - x
        diffs.append(s / n * 100)
    diffs.sort()
    return diffs[int(iters * 0.025)], diffs[int(iters * 0.975)]


def compare(tx, ty, common):
    X, Y = load(tx), load(ty)
    assert len(X) == len(Y), "两份报告条数不同"
    assert all(a["gold_sql"] == b["gold_sql"] for a, b in zip(X, Y)), "行序未对齐"
    broken = set()
    for t in set(common) | {tx, ty}:
        for i, r in enumerate(load(t)):
            if r["category"] == "gold_broken":
                broken.add(i)
    pairs = [(int(a["category"] == "ok"), int(b["category"] == "ok"))
             for i, (a, b) in enumerate(zip(X, Y)) if i not in broken]
    n = len(pairs)
    ex = sum(p[0] for p in pairs) / n * 100
    ey = sum(p[1] for p in pairs) / n * 100
    b = sum(1 for x, y in pairs if x == 1 and y == 0)
    c = sum(1 for x, y in pairs if x == 0 and y == 1)
    lo, hi = boot_ci(pairs)
    print("%s - %s   N=%d   %s=%.2f%%  %s=%.2f%%   diff=%+.2f   b/c=%d/%d   "
          "McNemar p=%.3g   95%%CI[%+.2f, %+.2f]"
          % (ty, tx, n, tx, ex, ty, ey, ey - ex, b, c, mcnemar_exact(b, c), lo, hi))


def percentile(vals, p):
    v = sorted(vals)
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def cost(tag):
    r = load(tag)
    lat = [float(x["latency_ms"]) for x in r if x.get("latency_ms") not in (None, "", "None")]
    tok = [float(x["out_tokens"]) for x in r if x.get("out_tokens") not in (None, "", "None")]
    print("%-18s 输出 token 中位数 %.0f   P50 延迟 %.0f ms   P95 延迟 %.0f ms"
          % (tag, statistics.median(tok), percentile(lat, 50), percentile(lat, 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("X", "Y"),
                    help="比较 Y−X,可重复")
    ap.add_argument("--grid", action="store_true",
                    help="把 BIRD 三种子的 12 次运行也纳入 gold_broken 剔除(BIRD 比较时使用)")
    ap.add_argument("--cost", nargs="*", default=[], help="打印这些报告的长度与延迟")
    args = ap.parse_args()
    for x, y in args.pair:
        common = GRID if (args.grid and not x.startswith("SP_")) else []
        compare(x, y, common)
    for t in args.cost:
        cost(t)


if __name__ == "__main__":
    main()
