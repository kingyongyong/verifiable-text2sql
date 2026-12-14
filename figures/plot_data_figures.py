"""生成论文的三张数据图：图 3（Spider 各组结果构成）、图 4（两数据集差值
森林图）与图 6（行级过滤构成图）。

视觉规范（字号、线宽、配色、纹理、箭头）全部取自 redraw_figures.py，与图 1、2、5 一致；
不依赖 matplotlib。所有数字直接由原始报告重算，不手抄：

- 图 3、图 4 读按 SQLite 双引号语义评分的逐条报告（论文口径，见
  eval_harness.py --sqlite-dq）：`results/reports/dq/report_*.detail.json`。
- 图 3：Spider 6 组配置、3 个种子汇总。评测对每条样本只给出一个类别
  （首个失败的检查），各类互斥且相加为 N，故用 100% 堆叠条而非分组柱。
- 图 4：误差线为跨种子 t 区间（df=2），与正文跨种子 t 检验同口径。
  v7 起 BIRD 的 C 组也有 3 个种子，全部比较均为三种子；_single()（配对
  bootstrap 区间）保留备用。
- 图 6 读 `results/governance/gb_{bird,spider}_dev2.json`（govern_bench_rw.py 修复基线后的重跑产物）。

黑白印刷（v10 起按期刊《图形规范要求》）：数据集靠形状区分（实心圆 / 空心方块），结果类别靠
灰度深浅与纹理区分：正确＝白，结果不符＝中灰，列名幻觉/泄漏＝深灰（白字），过度限制/静态校验失败＝45° 斜线。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import stats

from redraw_figures import (
    CANVAS_W, FS_BODY, FS_NOTE, FS_TITLE, GRAY_DARK, GRAY_MID, GRID, INK, LINE, MARGIN,
    PT, SW, SW_THIN, WHITE, B, Canvas, N, T, measure,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                               # 仓库根目录
REPORTS = Path(os.environ.get("OUT", REPO / "results" / "reports"))
GOV = Path(os.environ.get("GOV", REPO / "results" / "governance"))
# 论文口径（SQLite 双引号语义）的报告
REPORT_DIRS = (REPORTS / "dq",)
SEEDS = ("s42", "s1337", "s2024")
BAR_H = 12.5 * PT                                # 条形高度（图 3、图 6 相同）
ROW_H = 23 * PT                                  # 行距（图 3、图 6 相同）


# ---------------------------------------------------------------- 统计

def _load(tag: str) -> list[dict]:
    for d in REPORT_DIRS:
        p = d / f"report_{tag}.detail.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"report_{tag}.detail.json 不在 {REPORT_DIRS}")


BIRD_NAMES = {"A": "A_sqlsft", "B": "B_sqlrep", "C": "C_irraw", "D": "D_irl4con",
              "E": "E_irl4rep", "F": "F_sqlcon"}
SP_NAMES = {"A": "SP_A_sqlsft", "B": "SP_B_sqlrep", "C": "SP_C_irraw",
            "D": "SP_D_irl4con", "E": "SP_E_irl4rep", "F": "SP_F_sqlcon"}


def _sp_tag(g: str, s: str) -> str:
    """Spider 种子 42 的 A～E 沿用旧报告名（无种子后缀），其余带后缀。"""
    return SP_NAMES[g] if (s == "s42" and g != "F") else f"{SP_NAMES[g]}_{s}"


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


def _boot_ci(x: list[int], y: list[int], iters: int = 10000) -> tuple[float, float]:
    """配对 bootstrap：按题目整行重采样，取差值的 2.5% / 97.5% 分位。"""
    d = np.asarray(y) - np.asarray(x)
    rng = np.random.default_rng(0)
    means = np.concatenate([
        d[rng.integers(0, len(d), size=(1000, len(d)))].mean(axis=1)
        for _ in range(iters // 1000)
    ]) * 100
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _single(lo_tag: str, hi_tag: str) -> dict:
    lo, hi = _load(lo_tag), _load(hi_tag)
    keep = _common_keep(lo, hi)
    x, y = _ok(lo, keep), _ok(hi, keep)
    diff = (sum(y) - sum(x)) / len(keep) * 100
    ci = _boot_ci(x, y)
    return {"mean": diff, "lo": ci[0], "hi": ci[1], "seeds": [], "kind": "boot"}


def _three_seed(lo_g: str, hi_g: str, runs: dict) -> dict:
    keep = _common_keep(*runs.values())
    d = []
    for s in SEEDS:
        x, y = _ok(runs[(lo_g, s)], keep), _ok(runs[(hi_g, s)], keep)
        d.append((sum(y) - sum(x)) / len(keep) * 100)
    m = sum(d) / 3
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / 2)
    half = stats.t.ppf(0.975, 2) * sd / math.sqrt(3)
    return {"mean": m, "lo": m - half, "hi": m + half, "seeds": d, "kind": "t"}


def forest_data() -> list[tuple[str, str, dict, dict]]:
    # 公共分母取各数据集全部三种子运行（与表 3、supp_analysis.py 一致）
    bird = {(g, s): _load(f"{BIRD_NAMES[g]}_{s}") for g in "ABCDEF" for s in SEEDS}
    sp = {(g, s): _load(_sp_tag(g, s)) for g in "ABCDEF" for s in SEEDS}
    rows = [
        ("E − B", "主对比（均带修复）",
         _three_seed("B", "E", bird), _three_seed("B", "E", sp)),
        ("D − F", "表示差异（均带约束）",
         _three_seed("F", "D", bird), _three_seed("F", "D", sp)),
        ("D − C", "约束作用（IR 侧）",
         _three_seed("C", "D", bird), _three_seed("C", "D", sp)),
        ("F − A", "约束作用（SQL 侧）",
         _three_seed("A", "F", bird), _three_seed("A", "F", sp)),
        ("B − A", "修复增益（SQL 侧）",
         _three_seed("A", "B", bird), _three_seed("A", "B", sp)),
        ("E − D", "修复增益（IR 侧）",
         _three_seed("D", "E", bird), _three_seed("D", "E", sp)),
    ]
    for head, _, b, s in rows:
        print(f"  {head}: BIRD {b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]"
              f"  Spider {s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]")
    return rows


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


def _bar_segment(c: Canvas, x, y, w, fill, value, tcolor, *, show=True) -> bool:
    """一个堆叠段；数值标签放得下才标（纹理段加白底），返回是否已标注。"""
    c.rect(x, y, w, BAR_H, fill=fill, stroke=LINE, sw=SW_THIN, rx=0)
    if not show:
        return False
    txt = f"{value:.0f}" if abs(value - round(value)) < 1e-9 else f"{value:.2f}"   # 整数不带小数
    tw = measure(txt, FS_BODY)
    if tw + 30 > w:
        return False
    cy = y + BAR_H / 2
    if fill.startswith("url"):   # 纹理段：白底留足边距，不让纹理贴字
        c.rect(x + w / 2 - tw / 2 - 12, cy - FS_BODY * 0.75, tw + 24, FS_BODY * 1.5,
               fill=WHITE, stroke=LINE, sw=SW_THIN, rx=0)
    c.text(x + w / 2, cy + FS_BODY * 0.35, txt, FS_BODY, color=tcolor, anchor="middle")
    return True


def _notes(c: Canvas, y: float, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        c.label(MARGIN, y + FS_NOTE * 1.5 * i, N(line), limit=CANVAS_W - 2 * MARGIN,
                where="图注")


# ---------------------------------------------------------------- 图 4：森林图

def figure_forest() -> None:
    rows = forest_data()
    top, row_h, sub_gap = 150, 150, 54
    bottom = top + len(rows) * row_h
    c = Canvas(CANVAS_W, int(bottom + 170), "fig4_dataset_diffs")

    x_min, x_max = -8.0, 10.0
    px0, px1 = 470, 1250              # 绘图区

    def X(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * (px1 - px0)

    # 图例：形状 + 数据集名；统计口径写在一行注释里
    ly = 44
    _marker(c, MARGIN + 12, ly, "BIRD")
    c.text(MARGIN + 34, ly + FS_BODY * 0.35, "BIRD dev", FS_BODY)
    x2 = MARGIN + 34 + measure("BIRD dev", FS_BODY) + 50
    _marker(c, x2 + 12, ly, "Spider")
    c.text(x2 + 34, ly + FS_BODY * 0.35, "Spider dev", FS_BODY)
    c.label(MARGIN, ly + 52, N("大标记为 3 个种子的均值，误差线为跨种子 $t$ 区间（$df$=2），小标记为各种子的差值。"),
            limit=CANVAS_W - 2 * MARGIN)

    # 网格与零线；行间用细分隔线（不用底色）
    for v in range(int(x_min), int(x_max) + 1, 2):
        x = X(v)
        if v == 0:
            continue
        c.line(x, top, x, bottom, color=GRID, sw=SW_THIN)
    for k in range(1, len(rows)):
        c.line(MARGIN, top + k * row_h, CANVAS_W - MARGIN, top + k * row_h, color=GRID, sw=SW_THIN)
    c.line(X(0), top, X(0), bottom, color=LINE, sw=SW)
    c.line(px0, bottom, px1, bottom, color=LINE, sw=SW)
    for v in range(int(x_min), int(x_max) + 1, 2):
        x = X(v)
        c.line(x, bottom, x, bottom + 2 * PT, color=LINE, sw=SW)
        c.text(x, bottom + 2 * PT + FS_NOTE * 1.15, _fmt(float(v)).replace(".00", "") if v else "0",
               FS_NOTE, anchor="middle")
    c.text((px0 + px1) / 2, bottom + 2 * PT + FS_NOTE * 1.15 + FS_BODY * 1.6,
           "执行准确率差值（百分点），> 0 表示前者更高", FS_BODY, anchor="middle")

    # 右侧数值列
    vx = 1300
    c.label(vx, top - 18, N("差值 [95% 置信区间]"))
    for k, (head, sub, b, s) in enumerate(rows):
        y0 = top + k * row_h
        c.label(MARGIN, y0 + row_h / 2 - 4, T(head))
        c.label(MARGIN, y0 + row_h / 2 + FS_NOTE * 1.3, N(sub))
        for j, (d, ds) in enumerate(((b, "BIRD"), (s, "Spider"))):
            cy = y0 + row_h / 2 - sub_gap / 2 + j * sub_gap
            c.line(X(d["lo"]), cy, X(d["hi"]), cy, sw=SW)
            for e in (d["lo"], d["hi"]):
                c.line(X(e), cy - 2 * PT, X(e), cy + 2 * PT, sw=SW)
            for v in d["seeds"]:
                _marker(c, X(v), cy - 4.2 * PT, ds, scale=0.45)
            _marker(c, X(d["mean"]), cy, ds)
            _marker(c, vx + 10, cy, ds, scale=0.8)
            c.text(vx + 30, cy + FS_BODY * 0.35, ds, FS_BODY)
            c.text(vx + 140, cy + FS_BODY * 0.35,
                   f'{_fmt(d["mean"])}  [{_fmt(d["lo"])}, {_fmt(d["hi"])}]', FS_BODY)

    _notes(c, bottom + 2 * PT + FS_NOTE * 1.15 + FS_BODY * 1.6 + 56,
           ["按 SQLite 双引号语义评分；BIRD 分母 1532（剔除 2 条 gold 报错），Spider 分母 1034。"])
    c.save()


# ---------------------------------------------------------------- 图 3：Spider 结果构成

SP_GROUPS = [  # (组, 说明)；前 3 组为 SQL 路线，后 3 组为 IR 路线
    ("A", "SQL 微调"),
    ("F", "SQL + 语法约束"),
    ("B", "SQL + 修复"),
    ("C", "IR 无约束"),
    ("D", "IR + L4 约束"),
    ("E", "IR + L4 + 修复"),
]
SP_CATS = [  # (图例名, 并入的评测类别, 填充, 文字色)
    ("正确", ("ok",), WHITE, INK),
    ("结果不符", ("result_mismatch", "order_mismatch"), GRAY_MID, INK),
    ("列名幻觉", ("col_not_exist",), GRAY_DARK, WHITE),
    ("列归属错误", ("col_wrong_table",), "url(#p-hatch135)", INK),
    ("静态校验失败", ("static_invalid",), "url(#p-hatch45)", INK),
    ("其他", ("parse_error", "noncanonical", "compile_error", "exec_error"), "url(#p-dots)", INK),
]


def figure_spider_errors() -> None:
    data = {}
    for g, _ in SP_GROUPS:
        rows = [r for s in SEEDS for r in _load(_sp_tag(g, s))]   # 3 个种子汇总
        cnt: dict[str, int] = {}
        for r in rows:
            cnt[r["category"]] = cnt.get(r["category"], 0) + 1
        known = {k for _, ks, _, _ in SP_CATS for k in ks}
        assert set(cnt) <= known, (g, set(cnt) - known)
        data[g] = {"n": len(rows), "raw": cnt,
                   "pct": {name: sum(cnt.get(k, 0) for k in ks) / len(rows) * 100
                           for name, ks, _, _ in SP_CATS}}

    top, group_gap = 150, 30
    ax_y = top + 6 * ROW_H + group_gap + 10
    c = Canvas(CANVAS_W, int(ax_y + 330), "fig3_spider_errors")
    _legend(c, 44, [(name, fill) for name, _, fill, _ in SP_CATS])

    x0, bw, vx = 400, 1060, 1590           # 条形起点、宽度、右侧数值列中心
    c.label(vx, top - 18, N("执行准确率"), anchor="middle")
    ys = {}
    labelled: set[tuple[str, str]] = set()
    for k, (g, desc) in enumerate(SP_GROUPS):
        y = top + k * ROW_H + (group_gap if k >= 3 else 0)   # SQL 路线 / IR 路线之间留空
        ys[g] = y
        cy = y + ROW_H / 2
        c.label(MARGIN, cy + FS_TITLE * 0.35, T(g))
        c.label(MARGIN + 44, cy + FS_BODY * 0.35, B(desc))
        cursor, by = x0, cy - BAR_H / 2
        for name, _, fill, tcolor in SP_CATS:
            v = data[g]["pct"][name]
            w = v / 100 * bw
            if w <= 0:
                continue
            # 正确率已在右列给出，不在条内重复
            if _bar_segment(c, cursor, by, w, fill, v, tcolor, show=name != "正确"):
                labelled.add((g, name))
            cursor += w
        c.text(vx, cy + FS_BODY * 0.35, f'{data[g]["pct"]["正确"]:.2f}', FS_BODY, anchor="middle")

    # 在后一组上方标出相对前一组的准确率变化及其来源
    for a, b, what in (("A", "F", "约束"), ("A", "B", "修复（对 A）"), ("C", "D", "约束"), ("D", "E", "修复")):
        d = data[b]["pct"]["正确"] - data[a]["pct"]["正确"]
        c.text(vx, ys[b] + FS_NOTE * 0.3, f"{what} {_fmt(d)}", FS_NOTE, anchor="middle")

    # 横轴
    c.line(x0, ax_y, x0 + bw, ax_y, color=LINE, sw=SW)
    for v in range(0, 101, 20):
        x = x0 + v / 100 * bw
        c.line(x, ax_y, x, ax_y + 2 * PT, color=LINE, sw=SW)
        c.text(x, ax_y + 2 * PT + FS_NOTE * 1.15, f"{v}%", FS_NOTE, anchor="middle")

    def series(name: str) -> str:
        return "，".join(f"{g} {data[g]['pct'][name]:.2f}" for g, _ in SP_GROUPS)

    om = sorted({data[g]["raw"].get("order_mismatch", 0) for g, _ in SP_GROUPS})
    om_txt = f"各组 {om[0]} 条" if len(om) == 1 else f"各组 {om[0]}～{om[-1]} 条"
    # 条内放不下标签的类别，在图注中列出全部六组的数值
    lines = [f"$N$=3×{data['A']['n'] // 3}（3 个种子汇总），按 SQLite 双引号语义评分；"
             "每条样本按首个失败的检查归入唯一类别，各段之和为 100%。",
             f"结果不符含行序不符（{om_txt}）。"]
    for name, ks, _, _ in SP_CATS[2:]:
        if any(data[g]["pct"][name] > 0 and (g, name) not in labelled for g, _ in SP_GROUPS):
            extra = ""
            if name == "其他":
                parts = []
                for k, zh in (("parse_error", "格式错误"), ("noncanonical", "非规范形"),
                              ("compile_error", "编译失败"), ("exec_error", "执行报错")):
                    if any(data[g]["raw"].get(k, 0) for g, _ in SP_GROUPS):
                        parts.append(zh)
                extra = "（" + "、".join(parts) + "）"
            lines.append(f"{name}{extra}：{series(name)}。")
    _notes(c, ax_y + 2 * PT + FS_NOTE * 1.15 + 54, lines)
    c.save()


# ---------------------------------------------------------------- 图 6：构成图

CATS = [  # (键, 图例名, 填充, 文字色)
    ("OK", "正确", WHITE, INK),
    ("LEAK", "泄漏", GRAY_DARK, WHITE),
    ("OVER", "过度限制", "url(#p-hatch45)", INK),
    ("ERROR", "报错", "url(#p-dots)", INK),
    ("REFUSE", "拒绝", "url(#p-cross)", INK),
]
ROUTES = [("R0", "恒等"), ("R1", "正则"), ("R1S", "保守"), ("R2", "sqlglot"), ("R3", "IR")]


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

    top = 150
    y_note = top + len(ROUTES) * ROW_H + 60
    c = Canvas(CANVAS_W, int(y_note + FS_NOTE * 1.5 + 40), "fig6_row_filter")
    _legend(c, 44, [(name, fill) for _, name, fill, _ in CATS])

    label_w, gap = 230, 28
    pw = (CANVAS_W - MARGIN - label_w - 3 * gap - MARGIN) / 4
    for p, (title, n, data) in enumerate(panels):
        x0 = MARGIN + label_w + p * (pw + gap)
        c.label(x0, top - 18, T(title))
        c.label(x0 + pw, top - 18, N(n), anchor="end")
        for r, (key, _) in enumerate(ROUTES):
            y = top + r * ROW_H + (ROW_H - BAR_H) / 2
            cursor = x0
            for cat, _, fill, tcolor in CATS:
                v = data[key][cat]
                w = v / 100 * pw
                if w <= 0:
                    continue
                _bar_segment(c, cursor, y, w, fill, v, tcolor, show=v >= 15)
                cursor += w
    for r, (key, name) in enumerate(ROUTES):
        cy = top + r * ROW_H + ROW_H / 2
        c.label(MARGIN, cy + FS_TITLE * 0.35, T(key))
        c.label(MARGIN + measure(key, FS_TITLE, True) + 12, cy + FS_BODY * 0.35, B(name))

    names = {k: n for k, n, _, _ in CATS}

    def small(d: dict) -> str:
        return " / ".join(f"{names[k]} {v:.2f}" for k, v in d.items() if v > 0)

    _notes(c, y_note, [
        "数值为有效样本对上的比例（%），标注不小于 15% 且放得下的分段。扁平层上 R1～R3 均为 100% 正确，R0 为 100% 泄漏。",
        f"R1 总体：BIRD {small(bird['overall']['R1'])}；Spider {small(spider['overall']['R1'])}。",
    ])
    c.save()


def main() -> None:
    print("生成数据图：")
    figure_spider_errors()
    figure_forest()
    figure_governance()


if __name__ == "__main__":
    main()
