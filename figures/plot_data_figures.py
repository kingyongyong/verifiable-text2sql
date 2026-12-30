"""生成论文的三张数据图：图 3（两数据集差值森林图）、图 4（Spider 各组结果构成）
与图 6（行级过滤构成图）。

视觉规范（字号、线宽、灰度、纹理、箭头）全部取自 redraw_figures.py，与图 1、2、5 一致；
不依赖 matplotlib。所有数字直接由原始报告重算，不手抄：

- 图 3、图 4 读标准执行准确率口径的逐条报告 `v12/ex/`（论文主口径，由 exec_only.py 对静态检查
  判错的样本补做执行比对得到；原静态类别存于 static_category）。报告目录依次取环境变量 REPORTS、
  仓库的 results/reports、开发目录的 ../out。
- 图 3：误差线为按题配对 bootstrap 的 95% 区间（每题先取 3 个种子的平均差值，再对题目
  重抽样 10000 次），与 supp_analysis.py 的 boot_ci 逐值一致；小标记为各种子的差值。
- 图 4：Spider 7 组配置、3 个种子汇总，每条样本只归入一个类别；执行正确但
  GROUP BY 未覆盖全部非聚合列的部分单独列出。
- 图 6 读 `gb_{bird,spider}_dev2.json`（govern_bench_rw.py 修复基线后的重跑产物；仓库中位于
  results/governance/，可用环境变量 GOV 指定）。

黑白印刷：数据集靠形状区分（实心圆 / 空心方块），结果类别靠灰度深浅与矢量线条纹理区分。
运行后另写出 plot_data.json，内容为三张图的全部绘图数值。
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from redraw_figures import (
    CANVAS_W, FS_BODY, FS_NOTE, FS_TITLE, GRAY_DARK, GRAY_MID, GRID, HATCHES, INK, LINE, MARGIN,
    PT, SW, SW_THIN, WHITE, B, Canvas, N, T, measure,
)

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "compiler.py").is_file())   # 代码根目录


def _pick(env: str, *candidates: Path) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    return next((p for p in candidates if p.is_dir()), candidates[-1])


REPORTS = _pick("REPORTS", ROOT / "results" / "reports", ROOT.parent / "out")
GOV = _pick("GOV", ROOT / "results" / "governance", ROOT)
REPORT_DIRS = (REPORTS / "v12" / "ex",)          # 标准执行准确率口径
SEEDS = ("s42", "s1337", "s2024")
BAR_H = 11.5 * PT                                # 条形高度（图 4、图 6 相同）
ROW_H = 17.5 * PT                                # 行距（图 4、图 6 相同）
PLOT_DATA: dict = {}                             # 三张图的绘图数据，写入 plot_data.json


# ---------------------------------------------------------------- 统计

def _load(tag: str) -> list[dict]:
    for d in REPORT_DIRS:
        p = d / f"report_{tag}.detail.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"report_{tag}.detail.json 不在 {REPORT_DIRS}")


BIRD_NAMES = {"A": "A_sqlsft", "B": "B_sqlrep", "C": "C_irraw", "D": "D_irl4con",
              "E": "E_irl4rep", "F": "F_sqlcon", "G": "G_sqlconrep"}
SP_NAMES = {"A": "SP_A_sqlsft", "B": "SP_B_sqlrep", "C": "SP_C_irraw",
            "D": "SP_D_irl4con", "E": "SP_E_irl4rep", "F": "SP_F_sqlcon", "G": "SP_G_sqlconrep"}


def _sp_tag(g: str, s: str) -> str:
    """Spider 种子 42 的 A、C、D、E 沿用旧报告名（无种子后缀），其余带后缀。"""
    return SP_NAMES[g] if (s == "s42" and g in "ACDE") else f"{SP_NAMES[g]}_{s}"


def _ok(rows: list[dict], keep: list[int]) -> list[int]:
    return [int(rows[i]["category"] == "ok") for i in keep]


def _common_keep(*reports: list[dict]) -> list[int]:
    """任一报告判 gold_broken 的行一律剔除，保证所有比较同分母。"""
    n = len(reports[0])
    assert all(len(r) == n for r in reports)
    for r in reports[1:]:
        assert all(a["gold_sql"] == b["gold_sql"] for a, b in zip(reports[0], r)), "行序未对齐"
    broken = {i for r in reports for i, x in enumerate(r) if x["category"] == "gold_broken"}
    return [i for i in range(n) if i not in broken]


def _three_seed(lo_g: str, hi_g: str, runs: dict) -> dict:
    """3 个种子的差值、均值与按题 bootstrap 95% 区间（算法同 supp_analysis.boot_ci）。"""
    keep = _common_keep(*runs.values())
    X = [_ok(runs[(lo_g, s)], keep) for s in SEEDS]
    Y = [_ok(runs[(hi_g, s)], keep) for s in SEEDS]
    d = [(sum(y) - sum(x)) / len(keep) * 100 for x, y in zip(X, Y)]
    per_q = [sum(y[i] - x[i] for x, y in zip(X, Y)) / 3 for i in range(len(keep))]
    rng, n = random.Random(20261216), len(per_q)
    ms = sorted(sum(rng.choices(per_q, k=n)) / n * 100 for _ in range(10000))
    return {"mean": sum(d) / 3, "lo": ms[250], "hi": ms[9749], "seeds": d}


def forest_data() -> list[tuple[str, list[tuple[str, str, dict, dict]]]]:
    # 公共分母取各数据集全部三种子运行（与表 4、supp_analysis.py 一致）
    bird = {(g, s): _load(f"{BIRD_NAMES[g]}_{s}") for g in "ABCDEFG" for s in SEEDS}
    sp = {(g, s): _load(_sp_tag(g, s)) for g in "ABCDEFG" for s in SEEDS}
    spec = [("路线比较（IR 路线减 SQL 路线）",
             [("E", "G", "均有约束与修复"), ("D", "F", "均有约束，无修复"),
              ("E", "B", "均有修复，仅 IR 侧有约束"), ("C", "A", "均无约束与修复")]),
            ("约束的作用", [("D", "C", "IR 路线"), ("F", "A", "SQL 路线")]),
            ("修复的作用", [("E", "D", "IR 路线，有约束"), ("B", "A", "SQL 路线，无约束")])]
    groups = [(title, [(f"{hi} − {lo}", desc, _three_seed(lo, hi, bird), _three_seed(lo, hi, sp))
                       for hi, lo, desc in items]) for title, items in spec]
    for _, rows in groups:
        for head, _, b, s in rows:
            print(f"  {head}: BIRD {b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]"
                  f"  Spider {s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]")
    return groups


def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace("-", "−")


# ---------------------------------------------------------------- 共用画法

def _marker(c: Canvas, x: float, y: float, ds: str, scale: float = 1.0) -> None:
    """数据集标记：BIRD 为黑色实心圆，Spider 为空心方块（黑白印刷靠形状区分）。"""
    if ds == "BIRD":
        c.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{2.5 * PT * scale:.1f}" fill="{INK}"/>')
    else:
        a = 4.4 * PT * scale
        c.items.append(f'<rect x="{x - a / 2:.1f}" y="{y - a / 2:.1f}" width="{a:.1f}" height="{a:.1f}" '
                       f'fill="{WHITE}" stroke="{INK}" stroke-width="{SW:.2f}"/>')


def _legend(c: Canvas, y: float, cats: list[tuple[str, str]]) -> None:
    x = MARGIN
    for name, fill in cats:
        x += c.legend_swatch(x, y, fill, name) + 9 * PT


def _bar_segment(c: Canvas, x, y, w, fill, value, tcolor, *, show=True) -> None:
    """一个堆叠段；数值标签放得下才标（纹理段加白底）。"""
    txt = "100" if abs(value - 100) < 1e-9 else f"{value:.2f}"
    tw = measure(txt, FS_BODY)
    with c.group():
        c.filled(x, y, w, BAR_H, fill)
        if not show or tw + 10 > w:
            return
        cy = y + BAR_H / 2
        if fill in HATCHES:          # 纹理段：白底留出边距，不让线条贴字
            c.rect(x + w / 2 - tw / 2 - 6, cy - FS_BODY * 0.62, tw + 12, FS_BODY * 1.24,
                   fill=WHITE, stroke=WHITE, sw=0, rx=0)
        c.text(x + w / 2, cy + FS_BODY * 0.35, txt, FS_BODY, color=tcolor, anchor="middle")


# ---------------------------------------------------------------- 图 3：森林图

def figure_forest() -> None:
    groups = forest_data()
    PLOT_DATA["图3"] = [
        {"分组": title, "比较": head, "条件": desc, "数据集": ds, "均值差": d["mean"],
         "区间下限": d["lo"], "区间上限": d["hi"], **{k: v for k, v in zip(SEEDS, d["seeds"])}}
        for title, rows in groups for head, desc, b, s in rows for ds, d in (("BIRD", b), ("Spider", s))]
    top, head_h, row_h, sub_gap = 112, 50, 92, 40
    bottom = top + sum(head_h + row_h * len(rows) for _, rows in groups)
    axis_y = bottom + 6
    c = Canvas(CANVAS_W, int(axis_y + 2 * PT + FS_NOTE * 2.9), "fig3_route_diffs")
    left, right = MARGIN, CANVAS_W - MARGIN

    x_min, x_max = -5.0, 4.0
    px0, px1 = 560, 1370              # 绘图区

    def X(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * (px1 - px0)

    # 图例：形状表示数据集，大小表示均值或单个种子
    ly = 24
    x = left + 12
    for ds, name in (("BIRD", "BIRD 开发集"), ("Spider", "Spider 开发集")):
        _marker(c, x, ly, ds)
        c.text(x + 20, ly + FS_BODY * 0.35, name, FS_BODY)
        x += 20 + measure(name, FS_BODY) + 52
    c.label(x - 8, ly + FS_BODY * 0.35,
            B("大标记：3 个种子的均值；小标记：各种子的差值；误差线：按题 95% 置信区间"), limit=right - x + 8)

    vx = 1412
    c.label(vx, top - 16, T("均值差 [95% 置信区间]"))
    c.line(left, top, right, top, sw=SW)
    y = top
    for v in range(int(x_min), int(x_max) + 1):
        if v:
            c.line(X(v), top, X(v), axis_y, color=GRID, sw=SW_THIN)
    c.line(X(0), top, X(0), axis_y, color=LINE, sw=SW)
    for g, (title, rows) in enumerate(groups):
        if g:
            c.line(left, y, right, y, color=LINE, sw=SW_THIN)
        c.rect(left + 1, y + 7, measure(title, FS_TITLE, True) + 8, FS_TITLE * 1.35, fill=WHITE, stroke=WHITE, sw=0, rx=0)
        c.label(left + 2, y + 7 + FS_TITLE * 1.02, T(title), limit=px0 - left)
        y += head_h
        for head, desc, b, s in rows:
            cy0 = y + row_h / 2 - 4
            c.label(left + 26, cy0 + FS_BODY * 0.35, B(head))
            c.label(left + 126, cy0 + FS_BODY * 0.35, B(desc), limit=px0 - left - 126)
            for j, (d, ds) in enumerate(((b, "BIRD"), (s, "Spider"))):
                cy = cy0 - sub_gap / 2 + j * sub_gap
                c.line(X(d["lo"]), cy, X(d["hi"]), cy, sw=SW)
                for e in (d["lo"], d["hi"]):
                    c.line(X(e), cy - 1.7 * PT, X(e), cy + 1.7 * PT, sw=SW)
                for v in d["seeds"]:
                    _marker(c, X(v), cy - 3.7 * PT, ds, scale=0.45)
                _marker(c, X(d["mean"]), cy, ds)
                _marker(c, vx + 10, cy, ds, scale=0.8)
                c.text(vx + 34, cy + FS_BODY * 0.35,
                       f'{_fmt(d["mean"])}  [{_fmt(d["lo"])}, {_fmt(d["hi"])}]', FS_BODY)
            y += row_h

    # 横轴
    c.line(left, axis_y, right, axis_y, color=LINE, sw=SW)
    for v in range(int(x_min), int(x_max) + 1):
        c.line(X(v), axis_y, X(v), axis_y + 2 * PT, color=LINE, sw=SW)
        c.text(X(v), axis_y + 2 * PT + FS_NOTE * 1.0, f"{v:+d}".replace("-", "−") if v else "0",
               FS_NOTE, anchor="middle")
    c.text((px0 + px1) / 2, axis_y + 2 * PT + FS_NOTE * 2.45, "执行准确率之差（百分点）", FS_BODY, anchor="middle")
    c.save()


# ---------------------------------------------------------------- 图 4：Spider 结果构成

SP_GROUPS = [  # (组, 说明)；前 4 组为 SQL 路线，后 3 组为 IR 路线
    ("A", "SQL"),
    ("B", "SQL + 修复"),
    ("F", "SQL + 约束"),
    ("G", "SQL + 约束 + 修复"),
    ("C", "IR"),
    ("D", "IR + L4"),
    ("E", "IR + L4 + 修复"),
]
SP_CATS = [  # (图例名, 并入的评测类别, 填充, 文字色)
    ("正确", ("ok",), WHITE, INK),
    ("正确但未通过 GROUP BY 校验", ("ok_gb",), "hatch45", INK),
    ("结果不符", ("result_mismatch", "order_mismatch"), GRAY_MID, INK),
    ("列名幻觉", ("col_not_exist",), GRAY_DARK, WHITE),
    ("列归属错误", ("col_wrong_table",), "hatch135", INK),
    ("其他", ("parse_error", "noncanonical", "compile_error", "exec_error"), "horizontal", INK),
]


def figure_spider_errors() -> None:
    data = {}
    for g, _ in SP_GROUPS:
        rows = [r for s in SEEDS for r in _load(_sp_tag(g, s))]   # 3 个种子汇总
        cnt: dict[str, int] = {}
        for r in rows:
            k = r["category"]
            if k == "ok" and r.get("static_category") == "static_invalid":
                k = "ok_gb"
            cnt[k] = cnt.get(k, 0) + 1
        known = {k for _, ks, _, _ in SP_CATS for k in ks}
        assert set(cnt) <= known, (g, set(cnt) - known)
        data[g] = {"n": len(rows), "raw": cnt,
                   "pct": {name: sum(cnt.get(k, 0) for k in ks) / len(rows) * 100
                           for name, ks, _, _ in SP_CATS}}

    PLOT_DATA["图4"] = [{"组": g, "配置": desc, "预测数": data[g]["n"], **data[g]["pct"],
                        "标准 EX": data[g]["pct"]["正确"] + data[g]["pct"][SP_CATS[1][0]],
                        "计入校验": data[g]["pct"]["正确"]} for g, desc in SP_GROUPS]
    top, group_gap = 112, 20
    ax_y = top + 7 * ROW_H + group_gap + 6
    c = Canvas(CANVAS_W, int(ax_y + 2 * PT + FS_NOTE * 1.4), "fig4_spider_outcomes")
    _legend(c, 24, [(name, fill) for name, _, fill, _ in SP_CATS])

    x0, bw, vx = 330, 1310, 1736           # 条形起点、宽度、右侧数值列中心
    c.label(vx, top - 14, T("标准 EX"), anchor="middle")
    for k, (g, desc) in enumerate(SP_GROUPS):
        y = top + k * ROW_H + (group_gap if k >= 4 else 0)   # SQL 路线 / IR 路线之间留空
        cy = y + ROW_H / 2
        c.label(MARGIN, cy + FS_TITLE * 0.35, T(g))
        c.label(MARGIN + 40, cy + FS_BODY * 0.35, B(desc), limit=x0 - MARGIN - 40)
        cursor, by = x0, cy - BAR_H / 2
        for name, _, fill, tcolor in SP_CATS:
            v = data[g]["pct"][name]
            w = v / 100 * bw
            if w <= 0:
                continue
            _bar_segment(c, cursor, by, w, fill, v, tcolor)
            cursor += w
        strict = data[g]["pct"]["正确"]
        c.text(vx, cy + FS_BODY * 0.35, f'{strict + data[g]["pct"][SP_CATS[1][0]]:.2f}', FS_BODY, anchor="middle")

    # 横轴
    c.line(x0, ax_y, x0 + bw, ax_y, color=LINE, sw=SW)
    for v in range(0, 101, 20):
        x = x0 + v / 100 * bw
        c.line(x, ax_y, x, ax_y + 2 * PT, color=LINE, sw=SW)
        c.text(x, ax_y + 2 * PT + FS_NOTE * 1.0, f"{v}%", FS_NOTE, anchor="middle")
    c.save()


# ---------------------------------------------------------------- 图 6：构成图

CATS = [  # (键, 图例名, 填充, 文字色)
    ("OK", "正确", WHITE, INK),
    ("LEAK", "泄漏", GRAY_DARK, WHITE),
    ("OVER", "过度限制", "hatch45", INK),
    ("ERROR", "执行报错", "horizontal", INK),
    ("REFUSE", "拒绝", "cross", INK),
]
ROUTES = [("R0", "恒等"), ("R1", "正则"), ("R1S", "保守正则"), ("R2", "语法树"), ("R3", "IR 变换")]


def _parse_bench(path: Path) -> dict:
    """由 govern_bench_rw.py 的计数重算 row_filter 总体与嵌套层的五分类比例。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {"n_overall": d["kind"]["row_filter"]["effective"],
           "n_nested": d["kind"]["row_filter"]["nested"]}
    for part, src, n in (("overall", "eff", out["n_overall"]), ("nested", "nest", out["n_nested"])):
        out[part] = {}
        for route, _ in ROUTES:
            cnt = d[src]["row_filter"][route]
            assert sum(cnt.values()) == n and set(cnt) <= {k for k, *_ in CATS}, (path, part, route, cnt)
            out[part][route] = {k: cnt.get(k, 0) / n * 100 for k, *_ in CATS}
    return out


def figure_governance() -> None:
    bird = _parse_bench(GOV / "gb_bird_dev2.json")
    spider = _parse_bench(GOV / "gb_spider_dev2.json")
    panels = [
        ("BIRD 总体", f"$n$={bird['n_overall']}", bird["overall"]),
        ("BIRD 嵌套层", f"$n$={bird['n_nested']}", bird["nested"]),
        ("Spider 总体", f"$n$={spider['n_overall']}", spider["overall"]),
        ("Spider 嵌套层", f"$n$={spider['n_nested']}", spider["nested"]),
    ]

    PLOT_DATA["图6"] = [
        {"数据集与分层": title, "有效样本对": int(n.rsplit("=", 1)[1]), "实施方式": f"{key} {name}",
         **{zh: data[key][cat] for cat, zh, _, _ in CATS}}
        for title, n, data in panels for key, name in ROUTES]
    top = 112
    c = Canvas(CANVAS_W, int(top + len(ROUTES) * ROW_H + 4), "fig6_row_filter")
    _legend(c, 24, [(name, fill) for _, name, fill, _ in CATS])

    label_w, gap = 216, 24
    pw = (CANVAS_W - 2 * MARGIN - label_w - 3 * gap) / 4
    for p, (title, n, data) in enumerate(panels):
        x0 = MARGIN + label_w + p * (pw + gap)
        c.label(x0, top - 14, T(title))
        c.label(x0 + pw, top - 14, N(n), anchor="end")
        for r, (key, _) in enumerate(ROUTES):
            y = top + r * ROW_H + (ROW_H - BAR_H) / 2
            cursor = x0
            for cat, _, fill, tcolor in CATS:
                v = data[key][cat]
                w = v / 100 * pw
                if w <= 0:
                    continue
                _bar_segment(c, cursor, y, w, fill, v, tcolor)
                cursor += w
    for r, (key, name) in enumerate(ROUTES):
        cy = top + r * ROW_H + ROW_H / 2
        c.label(MARGIN, cy + FS_TITLE * 0.35, T(key))
        c.label(MARGIN + measure(key, FS_TITLE, True) + 12, cy + FS_BODY * 0.35, B(name))
    c.save()


def main() -> None:
    print("生成数据图：")
    figure_forest()
    figure_spider_errors()
    figure_governance()
    (HERE / "plot_data.json").write_text(json.dumps(PLOT_DATA, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
