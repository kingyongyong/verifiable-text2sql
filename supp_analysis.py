"""补充实验汇总：Spider 三种子 + SQL 约束基线（SQL-C），两种评分口径并列。

口径与 agg_seeds.py 一致：正确 = category == "ok"；公共分母剔除任一报告判
gold_broken 的行；逐种子 McNemar（精确二项），跨种子配对 t 检验（df=2）。

报告查找顺序（同名取第一个存在的）：
  原口径      SUPP/  → BASE/
  SQLite 口径  SUPP/dq/ → BASE/dq/
标签：BIRD  A_sqlsft_s42 … F_sqlcon_s42（SQL-C）
      Spider 种子 42 沿用旧名 SP_A_sqlsft；其余 SP_A_sqlsft_s1337、SP_F_sqlcon_s42 …

用法: python supp_analysis.py --base ../out --supp ../out/supp
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

SEEDS = [42, 1337, 2024]
NAMES = {"A": "A_sqlsft", "B": "B_sqlrep", "C": "C_irraw", "D": "D_irl4con",
         "E": "E_irl4rep", "F": "F_sqlcon"}
LABEL = {"A": "SQL", "B": "SQL+修复", "C": "IR 无约束", "D": "IR+L4",
         "E": "IR+L4+修复", "F": "SQL+语法约束"}


def tag(ds, g, s):
    t = NAMES[g]
    if ds == "spider":
        return f"SP_{t}" if (s == 42 and g != "F") else f"SP_{t}_s{s}"
    return f"{t}_s{s}"


def find(dirs, t):
    for d in dirs:
        p = Path(d) / f"report_{t}.detail.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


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


def run(ds, dirs, title):
    groups = "ABCDEF"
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
    for x, y in [("E", "B"), ("D", "A"), ("B", "A"), ("E", "D"), ("C", "A"),
                 ("D", "C"), ("F", "A"), ("D", "F"), ("C", "F")]:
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
            tt = f"｜均值 {m:+.2f}  t={t:+.2f}  p={p:.3f}"
        print(f"  {x}−{y}: " + "  ".join(cells) + tt)
    return data


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="原始报告目录（代码/out）")
    ap.add_argument("--supp", required=True, help="补充实验报告目录（代码/out/supp）")
    a = ap.parse_args()
    B, S = Path(a.base), Path(a.supp)
    for ds, name in [("bird", "BIRD dev"), ("spider", "Spider dev")]:
        run(ds, [S, B], f"{name}｜原口径（论文旧报告）")
        run(ds, [S / "dq", B / "dq"], f"{name}｜SQLite 双引号语义（新主口径）")


if __name__ == "__main__":
    main()
