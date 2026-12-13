"""生成论文的三张数据图：图 3（Spider 各组结果构成）、图 4（两数据集差值
森林图）与图 6（行级过滤构成图）。

与 redraw_figures.py 共用画布、字体度量与配色，因此风格与图 1、2、5 一致；
不依赖 matplotlib。所有数字直接由原始报告重算，不手抄：

- 图 3、图 4 读按 SQLite 双引号语义评分的逐条报告（论文口径，见
  eval_harness.py --sqlite-dq）：`results/reports/dq/report_*.detail.json`。
- 图 3：Spider 6 组配置、3 个种子汇总。评测对每条样本只给出一个类别
  （首个失败的检查），各类互斥且相加为 N，故用 100% 堆叠条而非分组柱。
- 图 4：三种子比较的误差线为跨种子 t 区间（df=2），与正文跨种子 t 检验
  同口径；单次实验（BIRD 的 D−C，C 组只在种子 42 上训练评测）为配对
  bootstrap 区间，与 agg_seeds.py 同法。
- 图 6 读 `results/governance/gb_{bird,spider}_dev2.json`（govern_bench_rw.py 修复基线后的重跑产物）。

灰度印刷约束：数据集靠形状区分（圆/方），结果类别靠明度与纹理区分。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import stats

from redraw_figures import (
    BLUE, Canvas, GRAY_FILL, INK, LINE, MUTED, ORANGE, ORANGE_FILL, RED, TEAL_FILL,
    WHITE, measure,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                               # 仓库根目录
REPORTS = Path(os.environ.get("OUT", REPO / "results" / "reports"))
GOV = Path(os.environ.get("GOV", REPO / "results" / "governance"))
# 论文口径（SQLite 双引号语义）的报告
REPORT_DIRS = (REPORTS / "dq",)
SEEDS = ("s42", "s1337", "s2024")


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
    bird = {(g, s): _load(f"{BIRD_NAMES[g]}_{s}") for g in "ABDEF" for s in SEEDS}
    sp = {(g, s): _load(_sp_tag(g, s)) for g in "ABCDEF" for s in SEEDS}
    rows = [
        ("E − B", "主对比（均带修复）",
         _three_seed("B", "E", bird), _three_seed("B", "E", sp)),
        ("D − F", "表示差异（均带约束）",
         _three_seed("F", "D", bird), _three_seed("F", "D", sp)),
        # BIRD 的 C 组为单次实验（种子 42）。C_irraw_s42 是 c_l4 的预测按表 3 同一口径
        # （eval_harness --static-check）重新评分的结果，与表 3 的 D 组种子 42 配对。
        ("D − C", "约束作用（IR 侧）",
         _single("C_irraw_s42", "D_irl4con_s42"), _three_seed("C", "D", sp)),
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


# ---------------------------------------------------------------- 图 4：森林图

def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace("-", "−")


def figure_forest() -> None:
    rows = forest_data()
    top, row_h, sub_gap = 200, 166, 62
    c = Canvas(1800, top + len(rows) * row_h + 230, "fig4_dataset_diffs")

    x_min, x_max = -8.0, 10.0
    px0, px1 = 560, 1330              # 绘图区

    def X(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * (px1 - px0)

    # 图例
    lx, ly = 60, 62
    c.items.append(f'<circle cx="{lx + 14}" cy="{ly}" r="13" fill="{BLUE}"/>')
    c.note(lx + 40, ly + 10, "BIRD dev：3 种子均值，误差线为跨种子 t 区间（df=2），小点为各种子", size=27, color=INK)
    c.items.append(f'<circle cx="{lx + 14}" cy="{ly + 50}" r="11" fill="white" stroke="{BLUE}" stroke-width="4"/>')
    c.note(lx + 40, ly + 60, "BIRD dev 单次实验（C 组仅种子 42）：误差线为配对 bootstrap 区间", size=27, color=INK)
    c.items.append(f'<rect x="{lx + 1}" y="{ly + 87}" width="26" height="26" fill="{ORANGE}"/>')
    c.note(lx + 40, ly + 110, "Spider dev：3 种子均值，误差线为跨种子 t 区间（df=2），小点为各种子", size=27, color=INK)

    bottom = top + len(rows) * row_h
    # 隔行底纹先画，网格与零线画在其上，保证每行都能看到零线
    for k in range(0, len(rows), 2):
        c.items.append(f'<rect x="40" y="{top + k * row_h}" width="1720" height="{row_h}" fill="{GRAY_FILL}"/>')
    # 网格与零线（刻度标签隔一取一，避免拥挤）
    for v in range(int(x_min), int(x_max) + 1):
        x = X(v)
        color, sw = (LINE, 3.0) if v == 0 else ("#D5DAE3", 1.6)
        c.items.append(f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{bottom}" '
                       f'stroke="{color}" stroke-width="{sw}"/>')
        if v % 2 == 0:
            c.note(x, bottom + 40, _fmt(float(v)).replace(".00", "") if v else "0",
                   size=27, anchor="middle")
    c.note((px0 + px1) / 2, bottom + 88, "执行准确率差值（百分点），> 0 表示前者更高",
           size=28, color=INK, anchor="middle")
    c.items.append(f'<line x1="{px0}" y1="{bottom}" x2="{px1}" y2="{bottom}" stroke="{LINE}" stroke-width="2.4"/>')

    # 右侧数值列表头
    vx = 1370
    c.caption(vx, top - 22, "差值 [95% 置信区间]", size=28, color=MUTED, weight=600)

    for k, (head, sub, b, s) in enumerate(rows):
        y0 = top + k * row_h
        c.caption(60, y0 + row_h / 2 - 6, head, size=38, weight=700)
        c.note(60, y0 + row_h / 2 + 38, sub, size=27)
        for j, (d, ds) in enumerate(((b, "BIRD"), (s, "Spider"))):
            cy = y0 + row_h / 2 - sub_gap / 2 + j * sub_gap
            color = BLUE if ds == "BIRD" else ORANGE
            c.items.append(f'<line x1="{X(d["lo"]):.1f}" y1="{cy}" x2="{X(d["hi"]):.1f}" y2="{cy}" '
                           f'stroke="{color}" stroke-width="4"/>')
            for e in (d["lo"], d["hi"]):
                c.items.append(f'<line x1="{X(e):.1f}" y1="{cy - 12}" x2="{X(e):.1f}" y2="{cy + 12}" '
                               f'stroke="{color}" stroke-width="4"/>')
            for v in d["seeds"]:
                c.items.append(f'<circle cx="{X(v):.1f}" cy="{cy - 22}" r="6" fill="{color}" opacity="0.75"/>')
            if ds == "Spider":
                c.items.append(f'<rect x="{X(d["mean"]) - 13:.1f}" y="{cy - 13}" width="26" height="26" '
                               f'fill="{color}" stroke="white" stroke-width="2"/>')
            elif d["kind"] == "t":
                c.items.append(f'<circle cx="{X(d["mean"]):.1f}" cy="{cy}" r="14" fill="{color}" '
                               f'stroke="white" stroke-width="2"/>')
            else:
                c.items.append(f'<circle cx="{X(d["mean"]):.1f}" cy="{cy}" r="12" fill="white" '
                               f'stroke="{color}" stroke-width="4"/>')
            label = f'{ds:<6}'
            c.note(vx, cy + 10, label.strip(), size=27, color=color)
            c.note(vx + 105, cy + 10,
                   f'{_fmt(d["mean"])}  [{_fmt(d["lo"])}, {_fmt(d["hi"])}]', size=28, color=INK)

    c.note(60, bottom + 140,
           "按 SQLite 双引号语义评分；BIRD 分母 1532（剔除 2 条 gold 报错），Spider 分母 1034；"
           "bootstrap 重采样 10000 次。",
           size=26, limit=1680)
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
    ("正确", ("ok",), TEAL_FILL, INK),
    ("结果不符", ("result_mismatch", "order_mismatch"), "#BCC3CF", INK),
    ("列名幻觉", ("col_not_exist",), RED, WHITE),
    ("列归属错误", ("col_wrong_table",), "url(#p-wrong)", INK),
    ("静态校验失败", ("static_invalid",), "url(#p-static)", INK),
    ("其他", ("parse_error", "noncanonical", "compile_error", "exec_error"), "url(#p-other)", INK),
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

    c = Canvas(1800, 1100, "fig3_spider_errors")
    c.items[1] = c.items[1].replace("</defs>", (
        f'<pattern id="p-static" width="12" height="12" patternUnits="userSpaceOnUse" '
        f'patternTransform="rotate(45)"><rect width="12" height="12" fill="{ORANGE_FILL}"/>'
        f'<rect width="3" height="12" fill="{ORANGE}"/></pattern>'
        f'<pattern id="p-wrong" width="14" height="14" patternUnits="userSpaceOnUse">'
        f'<rect width="14" height="14" fill="white"/>'
        f'<path d="M0,0 L14,14 M14,0 L0,14" stroke="{BLUE}" stroke-width="1.6"/></pattern>'
        f'<pattern id="p-other" width="12" height="12" patternUnits="userSpaceOnUse">'
        f'<rect width="12" height="12" fill="white"/><circle cx="6" cy="6" r="2.6" fill="{LINE}"/></pattern>'
        "</defs>"))

    lx = 60
    for name, _, fill, _ in SP_CATS:
        c.rect(lx, 40, 40, 30, fill=fill, stroke=LINE, sw=1.6, rx=3)
        c.note(lx + 52, 65, name, size=28, color=INK)
        lx += 52 + measure(name, 28) + 50

    x0, bw, vx = 410, 1060, 1640           # 条形起点、宽度、右侧数值列中心
    top, row_h, bar_h, group_gap = 160, 104, 58, 34
    c.note(vx, top - 20, "执行准确率", size=27, color=MUTED, anchor="middle")
    ys = {}
    labelled: set[tuple[str, str]] = set()
    for k, (g, desc) in enumerate(SP_GROUPS):
        y = top + k * row_h + (group_gap if k >= 3 else 0)   # SQL 路线 / IR 路线之间留空
        ys[g] = y
        cy = y + row_h / 2
        c.caption(60, cy + 12, g, size=34, weight=700)
        c.note(110, cy + 10, desc, size=29, color=INK)
        cursor, by = x0, cy - bar_h / 2
        for name, _, fill, tcolor in SP_CATS:
            v = data[g]["pct"][name]
            w = v / 100 * bw
            if w <= 0:
                continue
            c.rect(cursor, by, w, bar_h, fill=fill, stroke=LINE, sw=1.2, rx=0)
            txt = f"{v:.2f}"
            tw = measure(txt, 26)
            # 正确率已在右列给出，不在条内重复；纹理上的标签加白底
            if name != "正确" and tw + 14 <= w:
                if fill.startswith("url"):
                    c.rect(cursor + w / 2 - tw / 2 - 6, cy - 18, tw + 12, 36,
                           fill=WHITE, stroke=WHITE, sw=0, rx=4)
                c.note(cursor + w / 2, cy + 9.5, txt, size=26, color=tcolor, anchor="middle")
                labelled.add((g, name))
            cursor += w
        c.note(vx, cy + 11, f'{data[g]["pct"]["正确"]:.2f}', size=31, color=INK,
               anchor="middle")

    # 在后一组上方标出相对前一组的准确率变化及其来源
    for a, b, what in (("A", "F", "约束"), ("A", "B", "修复（对 A）"), ("C", "D", "约束"), ("D", "E", "修复")):
        d = data[b]["pct"]["正确"] - data[a]["pct"]["正确"]
        c.note(vx, ys[b] + 6, f"{what} {_fmt(d)}", size=24, color=MUTED, anchor="middle")

    # 刻度
    ax_y = ys["E"] + row_h + 6
    for v in range(0, 101, 20):
        x = x0 + v / 100 * bw
        c.items.append(f'<line x1="{x:.1f}" y1="{ax_y - 8}" x2="{x:.1f}" y2="{ax_y}" '
                       f'stroke="{LINE}" stroke-width="2"/>')
        c.note(x, ax_y + 32, f"{v}%", size=25, anchor="middle")
    c.items.append(f'<line x1="{x0}" y1="{ax_y}" x2="{x0 + bw}" y2="{ax_y}" '
                   f'stroke="{LINE}" stroke-width="2"/>')

    def series(name: str) -> str:
        return "，".join(f"{g} {data[g]['pct'][name]:.2f}" for g, _ in SP_GROUPS)

    om = sorted({data[g]["raw"].get("order_mismatch", 0) for g, _ in SP_GROUPS})
    om_txt = f"各组 {om[0]} 条" if len(om) == 1 else f"各组 {om[0]}～{om[-1]} 条"
    # 条内放不下标签的类别，在图注中列出全部六组的数值
    lines = [f"N=3×{data['A']['n'] // 3}（3 个种子汇总），按 SQLite 双引号语义评分；"
             "每条样本按首个失败的检查归入唯一类别，各段之和为 100%。"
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
    y_note = ax_y + 90
    for i, line in enumerate(lines):
        c.note(60, y_note + 40 * i, line, size=25, limit=1680)
    c.save()


# ---------------------------------------------------------------- 图 6：构成图

CATS = [  # (键, 图例名, 填充, 文字色)
    ("OK", "正确", TEAL_FILL, INK),
    ("LEAK", "泄漏", RED, WHITE),
    ("OVER", "过度限制", "url(#p-over)", INK),
    ("ERROR", "报错", "url(#p-err)", INK),
    ("REFUSE", "拒绝", "url(#p-ref)", INK),
]
ROUTES = [("R0", "R0 恒等"), ("R1", "R1 正则"), ("R1S", "R1S 保守"),
          ("R2", "R2 sqlglot"), ("R3", "R3 IR")]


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
        ("BIRD 总体", f"n={bird['n_overall']}", bird["overall"]),
        ("BIRD 嵌套层", f"n={bird['n_nested']}", bird["nested"]),
        ("Spider 总体", f"n={spider['n_overall']}", spider["overall"]),
        ("Spider 嵌套层", f"n={spider['n_nested']}", spider["nested"]),
    ]

    c = Canvas(1800, 820, "fig6_row_filter")
    c.items[1] = c.items[1].replace("</defs>", (
        f'<pattern id="p-over" width="14" height="14" patternUnits="userSpaceOnUse" '
        f'patternTransform="rotate(45)"><rect width="14" height="14" fill="{ORANGE_FILL}"/>'
        f'<rect width="5" height="14" fill="{ORANGE}"/></pattern>'
        f'<pattern id="p-err" width="12" height="12" patternUnits="userSpaceOnUse">'
        f'<rect width="12" height="12" fill="white"/><circle cx="6" cy="6" r="2.6" fill="{LINE}"/></pattern>'
        f'<pattern id="p-ref" width="16" height="16" patternUnits="userSpaceOnUse">'
        f'<rect width="16" height="16" fill="{GRAY_FILL}"/>'
        f'<path d="M0,0 L16,16 M16,0 L0,16" stroke="#A3ABBA" stroke-width="1.4"/></pattern>'
        "</defs>"))

    # 图例
    lx = 60
    for key, name, fill, _ in CATS:
        c.rect(lx, 40, 40, 30, fill=fill, stroke=LINE, sw=1.6, rx=3)
        c.note(lx + 52, 65, name, size=28, color=INK)
        lx += 52 + measure(name, 28) + 56

    label_w, gap = 205, 28
    pw = (1800 - 60 - label_w - 3 * gap - 40) / 4
    top, row_h, bar_h = 175, 104, 60
    for p, (title, n, data) in enumerate(panels):
        x0 = 60 + label_w + p * (pw + gap)
        c.caption(x0, top - 40, title, size=31, weight=700)
        c.note(x0 + pw, top - 40, n, size=26, anchor="end")
        for r, (key, _) in enumerate(ROUTES):
            y = top + r * row_h + (row_h - bar_h) / 2
            cursor = x0
            for cat, _, fill, tcolor in CATS:
                w = data[key][cat] / 100 * pw
                if w <= 0:
                    continue
                c.rect(cursor, y, w, bar_h, fill=fill, stroke=LINE, sw=1.2, rx=0)
                if data[key][cat] >= 15:
                    txt = f"{data[key][cat]:.2f}".rstrip("0").rstrip(".")
                    size = min(27.0, (w - 8) / measure(txt, 1))   # 窄分段缩字号
                    if size < 22:
                        print(f"  [警告] 标签 {txt} 在 {w:.0f}px 分段中字号仅 {size:.1f}")
                    c.note(cursor + w / 2, y + bar_h / 2 + size * 0.37, txt, size=size,
                           color=tcolor, anchor="middle")
                cursor += w
    for r, (_, name) in enumerate(ROUTES):
        c.caption(60, top + r * row_h + row_h / 2 + 11, name, size=30, weight=600)

    y_note = top + len(ROUTES) * row_h + 50
    c.note(60, y_note,
           "数值为有效样本对上的比例（%），只标注不小于 15% 的分段。扁平层上 R1～R3 均为 100% 正确，"
           "R0 为 100% 泄漏。", size=26, limit=1680)
    names = {k: n for k, n, _, _ in CATS}

    def small(d: dict) -> str:
        return " / ".join(f"{names[k]} {v:.2f}" for k, v in d.items() if v > 0)

    c.note(60, y_note + 44,
           f"R1 总体：BIRD {small(bird['overall']['R1'])}；Spider {small(spider['overall']['R1'])}。",
           size=26, limit=1680)
    c.save()


def main() -> None:
    print("生成数据图：")
    figure_spider_errors()
    figure_forest()
    figure_governance()


if __name__ == "__main__":
    main()
