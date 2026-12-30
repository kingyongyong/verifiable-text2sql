"""补充实验汇总：Spider 三种子 + SQL 约束基线（SQL-C），两种评分口径并列。

口径与 agg_seeds.py 一致：正确 = category == "ok"；公共分母剔除任一报告判
gold_broken 的行；逐种子 McNemar（精确二项），跨种子配对 t 检验（df=2）。

报告查找顺序（同名取第一个存在的）：
  原口径      SUPP/  → BASE/
  SQLite 口径  SUPP/dq/ → BASE/dq/
标签：BIRD  A_sqlsft_s42 … F_sqlcon_s42（SQL-C）
      Spider 种子 42 沿用旧名 SP_A_sqlsft；其余 SP_A_sqlsft_s1337、SP_F_sqlcon_s42 …

v12 起：--v12 目录优先（G 组 = SQL + 语法约束 + 修复；Spider B 组按 SQLite 双引号
语义诊断重跑），并在主口径上追加两项统计：
  Holm 校正   对同一数据集上的 4 组路线比较（E−G、E−B、D−F、C−A）的跨种子 p 值校正
  按题 bootstrap  每题先取 3 个种子的平均差值，再对题目重抽样，得 95% 百分位区间

用法: python supp_analysis.py --base ../out --supp ../out/supp [--v12 ../out/v12]
"""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

SEEDS = [42, 1337, 2024]
NAMES = {"A": "A_sqlsft", "B": "B_sqlrep", "C": "C_irraw", "D": "D_irl4con",
         "E": "E_irl4rep", "F": "F_sqlcon", "G": "G_sqlconrep"}
LABEL = {"A": "SQL", "B": "SQL+修复", "C": "IR 无约束", "D": "IR+L4",
         "E": "IR+L4+修复", "F": "SQL+语法约束",
         "G": "SQL+约束+修复"}
ROUTE = [("E", "G"), ("E", "B"), ("D", "F"), ("C", "A")]   # Holm 校正族
BOOT_N, BOOT_SEED = 10000, 20261216


def tag(ds, g, s):
    t = NAMES[g]
    if ds == "spider":
        return [f"SP_{t}_s{s}"] + ([f"SP_{t}"] if s == 42 else [])
    return [f"{t}_s{s}"]


def find(dirs, tags):
    for d in dirs:
        for t in tags:
            p = Path(d) / f"report_{t}.detail.json"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
    return None


def holm(ps):
    """Holm 逐步校正，返回与输入同序的校正后 p 值。"""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run_max = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run_max
    return out


def boot_ci(per_q):
    """按题重抽样的 95% 百分位区间（百分点）。per_q：每题 3 种子平均差值。"""
    rng = random.Random(BOOT_SEED)
    n = len(per_q)
    ms = sorted(sum(rng.choices(per_q, k=n)) / n * 100 for _ in range(BOOT_N))
    return ms[int(0.025 * BOOT_N)], ms[int(0.975 * BOOT_N) - 1]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)
    chi = (abs(b - c) - 1.0) ** 2 / n
    return math.erfc(math.sqrt(chi / 2.0))


def t_df2(ds):
    """配对 t 检验，n=3（df=2），双侧 p 的闭式：p = 1 - |t|/sqrt(t²+2)。"""
    n = len(ds)
    m = sum(ds) / n
    sdv = math.sqrt(sum((x - m) ** 2 for x in ds) / (n - 1))
    if sdv == 0:
        return m, float("inf"), 0.0
    t = m / (sdv / math.sqrt(n))
    return m, t, 1 - abs(t) / math.sqrt(t * t + 2)


def run(ds, dirs, title, extra=False):
    groups = "ABCDEFG"
    data = {(g, s): find(dirs, tag(ds, g, s)) for g in groups for s in SEEDS}
    broken = {i for r in data.values() if r for i, x in enumerate(r)
              if x["category"] == "gold_broken"}
    keep = lambda r: [x for i, x in enumerate(r) if i not in broken]  # noqa: E731
    acc = {}
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(f"  {'组':<16}{'s42':>8}{'s1337':>8}{'s2024':>8}{'均值':>8}{'sd':>6}  "
          f"幽灵列  归属错  解析错  静态错  执行错")
    for g in groups:
        row, cats = [], Counter()
        for s in SEEDS:
            r = data[(g, s)]
            if r is None:
                row.append(None)
                continue
            rr = keep(r)
            row.append(sum(x["category"] == "ok" for x in rr) / len(rr) * 100)
            cats.update(x["category"] for x in rr)
        have = [x for x in row if x is not None]
        if not have:
            continue
        acc[g] = row
        n_all = sum(cats.values())
        m = sum(have) / len(have)
        sdv = (math.sqrt(sum((x - m) ** 2 for x in have) / (len(have) - 1))
               if len(have) > 1 else float("nan"))
        cells = "".join(f"{x:8.2f}" if x is not None else f"{'—':>8}" for x in row)
        pct = lambda k: cats[k] / n_all * 100  # noqa: E731
        print(f"  {g} {LABEL[g]:<14}{cells}{m:8.2f}{sdv:6.2f}  "
              f"{pct('col_not_exist'):6.2f}  {pct('col_wrong_table'):6.2f}  "
              f"{pct('parse_error'):6.2f}  {pct('static_invalid'):6.2f}  "
              f"{pct('exec_error'):6.2f}")
    print("\n  比较 X−Y：逐种子 diff（b/c, McNemar p）｜跨种子 t 检验")
    pv = {}
    for x, y in [("E", "B"), ("D", "A"), ("B", "A"), ("E", "D"), ("C", "A"),
                 ("D", "C"), ("F", "A"), ("D", "F"), ("C", "F"),
                 ("E", "G"), ("G", "F"), ("G", "B")]:
        if x not in acc or y not in acc:
            continue
        diffs, cells = [], []
        for k, s in enumerate(SEEDS):
            X, Y = data[(x, s)], data[(y, s)]
            if X is None or Y is None:
                cells.append("—")
                continue
            X, Y = keep(X), keep(Y)
            b = sum(ry["category"] == "ok" and rx["category"] != "ok" for rx, ry in zip(X, Y))
            c = sum(rx["category"] == "ok" and ry["category"] != "ok" for rx, ry in zip(X, Y))
            d = (c - b) / len(X) * 100
            diffs.append(d)
            cells.append(f"{d:+.2f}({b}/{c},p={mcnemar(b, c):.2g})")
        tt = ""
        if len(diffs) == 3:
            m, t, p = t_df2(diffs)
            pv[(x, y)] = p
            tt = f"｜均值 {m:+.2f}  t={t:+.2f}  p={p:.3f}"
        print(f"  {x}−{y}: " + "  ".join(cells) + tt)
    if extra and all(c in pv for c in ROUTE):
        adj = holm([pv[c] for c in ROUTE])
        print("\n  Holm 校正（4 组路线比较）：" + "  ".join(
            f"{x}−{y} p={pv[(x, y)]:.3f}→{a:.3f}" for (x, y), a in zip(ROUTE, adj)))
    if extra:
        print("  按题 bootstrap 95% 区间：")
        for x, y in pv:
            X = [keep(data[(x, s)]) for s in SEEDS]
            Y = [keep(data[(y, s)]) for s in SEEDS]
            per_q = [sum((a["category"] == "ok") - (b["category"] == "ok")
                         for a, b in zip(qa, qb)) / 3
                     for qa, qb in zip(zip(*X), zip(*Y))]
            lo, hi = boot_ci(per_q)
            print(f"    {x}−{y}: {sum(per_q) / len(per_q) * 100:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return data


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="原始报告目录（代码/out）")
    ap.add_argument("--supp", required=True, help="补充实验报告目录（代码/out/supp）")
    ap.add_argument("--v12", help="v12 补充报告目录（代码/out/v12，只有 dq 口径）")
    a = ap.parse_args()
    B, S = Path(a.base), Path(a.supp)
    for ds, name in [("bird", "BIRD dev"), ("spider", "Spider dev")]:
        run(ds, [S, B], f"{name}｜原口径（论文旧报告）")
        new = ([Path(a.v12) / "dq"] if a.v12 else []) + [S / "dq", B / "dq"]
        run(ds, new, f"{name}｜严格口径 EX-S（静态校验 + 执行）", extra=True)
        if a.v12:      # v12 起的主口径：标准执行准确率（exec_only.py 产出）
            run(ds, [Path(a.v12) / "ex"], f"{name}｜标准执行准确率 EX（主口径）", extra=True)


if __name__ == "__main__":
    main()
