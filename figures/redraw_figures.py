"""生成论文图 1—3 的投稿级 SVG 与高清 PNG。

与初版的关键差别：文字宽度不再靠经验系数估算，而是用 Pillow 加载
Word/浏览器实际使用的同一批字体（微软雅黑 + Consolas）逐字符度量，
再按容器可用宽高自动缩放字号。所有文字因此保证落在边框内部。

设计约束：
1. 画布宽 1800，在 Word 中占 14.82 cm，故 1 单位 ≈ 0.0082 cm；
   正文字号不低于 26 单位（约 6.1 pt），标题 34～40 单位。
2. 颜色只作辅助，灰度打印时仍可由边框、标题与文字区分。
3. 连线与线上标注均绕开图框与面板标题，不允许压线或跨框。
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from PIL import ImageFont

OUT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 字体与度量

FONT_FILES = {
    "sans": r"C:\Windows\Fonts\msyh.ttc",
    "mono": r"C:\Windows\Fonts\consola.ttf",
}
FONT_STACK = {
    "sans": "Microsoft YaHei, Noto Sans CJK SC, SimHei, sans-serif",
    "mono": "Consolas, Cascadia Mono, Noto Sans Mono CJK SC, monospace",
}
REF_SIZE = 100  # 以 100 px 度量一次后按比例换算，避免反复加载字体

_font_cache: dict[str, ImageFont.FreeTypeFont] = {}
_char_cache: dict[tuple[str, str], float] = {}


def _font(family: str) -> ImageFont.FreeTypeFont:
    if family not in _font_cache:
        _font_cache[family] = ImageFont.truetype(FONT_FILES[family], REF_SIZE)
    return _font_cache[family]


def _is_wide(ch: str) -> bool:
    """CJK 及全角标点：等宽字体没有这些字形，浏览器会回退到中文字体。"""
    code = ord(ch)
    return (
        0x1100 <= code <= 0x115F
        or 0x2E80 <= code <= 0xA4CF
        or 0xAC00 <= code <= 0xD7A3
        or 0xF900 <= code <= 0xFAFF
        or 0xFE30 <= code <= 0xFE4F
        or 0xFF00 <= code <= 0xFF60
        or 0xFFE0 <= code <= 0xFFE6
    )


def measure(text: str, size: float, family: str = "sans") -> float:
    """按浏览器的字体回退规则逐字符度量文本宽度。"""
    total = 0.0
    for ch in text:
        effective = "sans" if (family == "mono" and _is_wide(ch)) else family
        key = (effective, ch)
        if key not in _char_cache:
            _char_cache[key] = _font(effective).getlength(ch)
        total += _char_cache[key]
    return total * size / REF_SIZE


# ---------------------------------------------------------------- 视觉规范

INK = "#172033"
MUTED = "#59637A"
LINE = "#33415C"
GRAY_FILL = "#F5F7FA"
WHITE = "#FFFFFF"
BLUE, BLUE_FILL = "#1F4E9C", "#E8F1FC"
TEAL, TEAL_FILL = "#0F6E66", "#E6F5F2"
ORANGE, ORANGE_FILL = "#A85A08", "#FFF3E3"
RED, RED_FILL = "#9C332B", "#FBEBEA"

LINE_HEIGHT = 1.36
MIN_SIZE = 24.0  # 低于该字号会在生成时告警


@dataclass
class Line:
    """一行文字及其基准样式；实际字号会按容器统一缩放。"""

    text: str
    size: float = 30
    weight: int = 400
    color: str = INK
    family: str = "sans"


@dataclass
class Canvas:
    width: int
    height: int
    name: str
    items: list[str] = field(default_factory=list)
    panels: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        markers = "".join(
            f'<marker id="a-{key}" markerWidth="11" markerHeight="11" refX="9.2" '
            f'refY="5.5" orient="auto" markerUnits="strokeWidth">'
            f'<path d="M0.4,0.8 L9.6,5.5 L0.4,10.2 Z" fill="{color}"/></marker>'
            for key, color in (
                ("line", LINE), ("blue", BLUE), ("teal", TEAL),
                ("orange", ORANGE), ("red", RED), ("muted", MUTED),
            )
        )
        self.items += [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}">',
            f"<defs>{markers}</defs>",
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    # ------------------------------------------------------------ 基础图元

    def rect(self, x, y, w, h, *, fill=WHITE, stroke=LINE, sw=3.0, rx=12, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{ds}/>'
        )

    def path(self, d, *, color=LINE, sw=3.4, arrow="line", dash=None):
        marker = f' marker-end="url(#a-{arrow})"' if arrow else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<path d="{d}" stroke="{color}" stroke-width="{sw}" fill="none" '
            f'stroke-linejoin="round"{marker}{ds}/>'
        )

    def arrow(self, x1, y1, x2, y2, *, color=LINE, sw=3.4, arrow="line", dash=None):
        self.path(f"M {x1} {y1} L {x2} {y2}", color=color, sw=sw, arrow=arrow, dash=dash)

    def _text(self, x, y, text, size, *, color=INK, weight=400, family="sans", anchor="start"):
        # xml:space="preserve" 保住 SQL 的行首缩进，否则 SVG 会折叠前导空白
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" xml:space="preserve" text-anchor="{anchor}" '
            f'fill="{color}" font-family="{FONT_STACK[family]}" font-size="{size:.1f}" '
            f'font-weight="{weight}">{escape(text)}</text>'
        )

    # ------------------------------------------------------------ 自适应排版

    def _scale(self, lines: list[Line], max_w: float, max_h: float | None) -> float:
        scale = 1.0
        for line in lines:
            width = measure(line.text, line.size, line.family)
            if width > 0:
                scale = min(scale, max_w / width)
        if max_h is not None:
            block = sum(line.size for line in lines) * LINE_HEIGHT
            if block > 0:
                scale = min(scale, max_h / block)
        return scale

    def _warn(self, where: str, lines: list[Line], scale: float) -> None:
        smallest = min(line.size for line in lines) * scale
        if smallest < MIN_SIZE:
            self.warnings.append(f"{where}: 最小字号 {smallest:.1f} < {MIN_SIZE}")

    def block(
        self, lines: list[Line], x, y, w, h, *, align="center", where="block"
    ) -> None:
        """在给定矩形内排版一组文字，自动缩放到完全放得下。"""
        scale = self._scale(lines, w, h)
        self._warn(where, lines, scale)
        total = sum(line.size for line in lines) * LINE_HEIGHT * scale
        cursor = y + (h - total) / 2
        for line in lines:
            size = line.size * scale
            cursor += size * LINE_HEIGHT
            baseline = cursor - size * LINE_HEIGHT * 0.30
            if align == "center":
                self._text(x + w / 2, baseline, line.text, size, color=line.color,
                           weight=line.weight, family=line.family, anchor="middle")
            else:
                self._text(x, baseline, line.text, size, color=line.color,
                           weight=line.weight, family=line.family, anchor="start")

    def box(
        self, x, y, w, h, lines: list[Line], *, fill=WHITE, stroke=LINE, sw=3.0,
        rx=12, pad_x=26, pad_y=18, align="center", name=None,
    ) -> None:
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx)
        inner_x = x + pad_x if align == "left" else x + pad_x
        inner_w = w - 2 * pad_x
        self.block(lines, inner_x, y + pad_y, inner_w, h - 2 * pad_y,
                   align=align, where=name or "box")
        if name:
            self.panels.append((name, x, y, w, h))

    def caption(self, x, y, text, *, size=36, color=INK, weight=700, limit=None):
        """面板标题，左对齐；超过 limit 宽度时自动缩字号。"""
        scale = 1.0
        if limit:
            width = measure(text, size)
            if width > limit:
                scale = limit / width
        self._text(x, y, text, size * scale, color=color, weight=weight)

    def note(self, x, y, text, *, size=27, color=MUTED, anchor="start", limit=None):
        scale = 1.0
        if limit:
            width = measure(text, size)
            if width > limit:
                scale = limit / width
        self._text(x, y, text, size * scale, color=color, anchor=anchor)

    def badge(self, cx, cy, text, *, size=27, fill=GRAY_FILL, stroke=LINE, weight=600):
        w = measure(text, size) + 2 * 24
        h = size * 2.0
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=fill, stroke=stroke, sw=2.4, rx=h / 2)
        self._text(cx, cy + size * 0.35, text, size, color=stroke, weight=weight, anchor="middle")
        return w

    def line_label(self, cx, cy, text, *, size=27, color=MUTED):
        """画在连线上的标注：用白底遮住线条，宽度由实测文字决定。"""
        w = measure(text, size) + 2 * 16
        h = size * 1.7
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=WHITE, stroke=WHITE, sw=0, rx=4)
        self._text(cx, cy + size * 0.35, text, size, color=color, anchor="middle")
        return w

    # ------------------------------------------------------------ 校验与输出

    def check_panels(self) -> None:
        for i, (n1, x1, y1, w1, h1) in enumerate(self.panels):
            if x1 < 0 or y1 < 0 or x1 + w1 > self.width or y1 + h1 > self.height:
                self.warnings.append(f"{n1}: 超出画布")
            for n2, x2, y2, w2, h2 in self.panels[i + 1:]:
                if x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1:
                    self.warnings.append(f"{n1} 与 {n2} 重叠")

    def save(self, png_width: int = 3000) -> None:
        self.check_panels()
        for warning in self.warnings:
            print(f"  [警告] {self.name}: {warning}")
        self.items.append("</svg>")
        svg_path = OUT / f"{self.name}.svg"
        png_path = OUT / f"{self.name}.png"
        svg_path.write_text("\n".join(self.items), encoding="utf-8")
        _render_png(svg_path, png_path, png_width, self.width, self.height)
        print(f"  {svg_path.name} / {png_path.name}  ({self.width}×{self.height})")


def _render_png(svg: Path, png: Path, png_width: int, w: int, h: int) -> None:
    """Windows 上 Cairo 缺原生 DLL，改用已安装的 Edge 无头渲染。"""
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    edge = next((p for p in candidates if p.is_file()), None)
    if edge is None:
        raise RuntimeError("未找到 Microsoft Edge，无法把 SVG 渲染为 PNG")
    subprocess.run(
        [
            str(edge), "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={w},{h}",
            f"--force-device-scale-factor={png_width / w}",
            f"--screenshot={png.resolve()}", svg.resolve().as_uri(),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


# ---------------------------------------------------------------- 图 1

def figure1() -> None:
    c = Canvas(1800, 1220, "fig1_architecture")

    # 约束语法按库编译，自上方汇入生成阶段
    c.box(620, 70, 600, 170, [
        Line("约束语法（JSON Schema）", 33, 700, BLUE),
        Line("77 个闭集终结符", 29),
        Line("按数据库编译 L1 → L2 → L3 → L4", 29),
    ], fill=BLUE_FILL, stroke=BLUE, name="G 约束语法")
    c.arrow(920, 240, 920, 290, color=BLUE, arrow="blue")

    # 第一行：输入 → 受约束生成 → 规范 IR
    c.box(60, 290, 440, 260, [
        Line("自然语言问题 q", 35, 650),
        Line("数据库模式 S", 35, 650),
        Line("拼接为提示模板", 27, 400, MUTED),
    ], fill=GRAY_FILL, name="A 输入")
    c.box(620, 290, 600, 260, [
        Line("Qwen2.5-Coder-7B", 37, 700, BLUE),
        Line("LoRA 微调 · 温度 0", 29),
        Line("xgrammar 约束解码", 29),
        Line("L1 结构 → L2 闭集 → L3 模式项 → L4 列—表绑定", 26, 400, MUTED),
    ], fill=BLUE_FILL, stroke=BLUE, name="B 生成")
    c.box(1340, 290, 400, 260, [
        Line("规范 JSON-IR", 37, 700, TEAL),
        Line("真实表名 / 列名", 29),
        Line("方言无关", 29),
        Line("编码唯一 · 零 SQL 原文透传", 26, 400, MUTED),
    ], fill=TEAL_FILL, stroke=TEAL, name="C 中间表示")
    c.arrow(500, 420, 620, 420, color=BLUE, arrow="blue")
    c.arrow(1220, 420, 1340, 420, color=TEAL, arrow="teal")

    # IR 下行进入保证网关：折线绕开两行图框，不与修复回路相交
    c.path("M 1540 550 L 1540 690 L 370 690 L 370 720", color=TEAL, arrow="teal")
    c.line_label(955, 690, "IR 进入编译前保证网关", color=TEAL)

    # 修复回路：从网关折返生成阶段，走更靠上的通道
    c.path("M 150 720 L 150 620 L 700 620 L 700 550",
           color=MUTED, sw=3.0, arrow="muted", dash="13,9")
    c.line_label(425, 620, "失败诊断回填（≤ 2 轮）")

    # 第二行：保证网关 → 确定性编译 → 目标方言输出
    c.rect(60, 720, 660, 260, fill=WHITE, stroke=TEAL, sw=3.6, rx=16)
    c.panels.append(("D 保证网关", 60, 720, 660, 260))
    c.block([Line("编译前保证网关", 33, 700, TEAL)], 60, 730, 660, 48, where="D 标题")
    c.box(90, 800, 290, 150, [
        Line("静态校验", 29, 700, TEAL),
        Line("规范形 / 作用域", 24),
        Line("聚合与分组覆盖", 24),
    ], fill=TEAL_FILL, stroke=TEAL, sw=2.4, rx=10, pad_x=16, pad_y=12)
    c.box(430, 800, 260, 150, [
        Line("治理算子", 29, 700, TEAL),
        Line("行过滤 / 脱敏", 24),
        Line("白名单 / 黑名单", 24),
    ], fill=TEAL_FILL, stroke=TEAL, sw=2.4, rx=10, pad_x=16, pad_y=12)
    c.arrow(380, 875, 430, 875, color=TEAL, sw=2.8, arrow="teal")

    c.box(780, 720, 440, 260, [
        Line("确定性多方言编译器", 33, 700, ORANGE),
        Line("递归下降 · 输出唯一", 28),
        Line("无等价写法则显式报错", 28),
    ], fill=ORANGE_FILL, stroke=ORANGE, name="E 编译器")
    c.box(1300, 720, 440, 260, [
        Line("目标方言 SQL", 33, 700),
        Line("SQLite · MySQL", 28),
        Line("PostgreSQL · SQL Server", 28),
        Line("目标方言后移", 26, 400, MUTED),
    ], fill=GRAY_FILL, stroke=ORANGE, name="F 输出")
    c.arrow(720, 850, 780, 850, color=ORANGE, arrow="orange")
    c.arrow(1220, 850, 1300, 850, color=ORANGE, arrow="orange")

    # 拒绝分支：编译前终止
    c.arrow(390, 980, 390, 1040, color=RED, arrow="red")
    c.box(120, 1040, 540, 120, [
        Line("拒绝型策略 / 校验失败", 29, 700, RED),
        Line("fail closed：编译前终止，不产出 SQL", 26, 400, RED),
    ], fill=RED_FILL, stroke=RED, pad_y=14, name="拒绝分支")

    c.save()


# ---------------------------------------------------------------- 图 2

def figure2() -> None:
    c = Canvas(1800, 1520, "fig2_ir_example")

    # (a) 自然语言与模式
    c.caption(70, 95, "(a) 自然语言问题与数据库模式", limit=620)
    c.rect(60, 120, 640, 440, fill=GRAY_FILL, stroke=LINE)
    c.panels.append(("(a) 面板", 60, 120, 640, 440))
    # 示例取自 BIRD 开发集第 46 题（california_schools），(d) 为 compiler.py 的实际输出
    c.block([
        Line("1～12 年级在读人数最多的", 33, 650),
        Line("州立特殊学校是哪所？", 33, 650),
        Line("外部知识：州立特殊学校指 DOC = 31", 26, 400, MUTED),
    ], 95, 150, 570, 170, align="left", where="(a) 问题")
    c.note(95, 358, "相关数据库模式", size=27)
    c.box(95, 380, 250, 150, [
        Line("schools", 29, 700, BLUE),
        Line("School · DOC", 25),
        Line("CDSCode", 25),
    ], fill=BLUE_FILL, stroke=BLUE, sw=2.4, rx=10, pad_x=14, pad_y=12)
    c.box(375, 380, 290, 150, [
        Line("frpm", 29, 700, ORANGE),
        Line("CDSCode", 25),
        Line("Enrollment (K-12)", 25),
    ], fill=ORANGE_FILL, stroke=ORANGE, sw=2.4, rx=10, pad_x=14, pad_y=12)

    # (b) gold SQL
    c.caption(810, 95, "(b) gold SQL（SQLite）", limit=920)
    c.rect(800, 120, 940, 440, fill=WHITE, stroke=LINE)
    c.panels.append(("(b) 面板", 800, 120, 940, 440))
    c.block([
        Line("SELECT T2.School", 35, 400, INK, "mono"),
        Line("FROM frpm AS T1", 35, 400, INK, "mono"),
        Line("INNER JOIN schools AS T2", 35, 400, INK, "mono"),
        Line("  ON T1.CDSCode = T2.CDSCode", 35, 400, INK, "mono"),
        Line("WHERE T2.DOC = 31", 35, 400, INK, "mono"),
        Line("ORDER BY T1.`Enrollment (K-12)` DESC", 35, 400, INK, "mono"),
        Line("LIMIT 1", 35, 400, INK, "mono"),
    ], 840, 140, 860, 340, align="left", where="(b) SQL")
    c.note(840, 528, "SQL 同时承载查询语义与目标方言形式，二者未解耦", size=28)
    c.arrow(700, 340, 800, 340)

    # (b) → (c)：折线避开两个面板标题
    c.path("M 1270 560 L 1270 620 L 800 620 L 800 690", color=TEAL, arrow="teal")
    c.line_label(1035, 620, "SQL → 规范 IR", color=TEAL)

    # (c) 规范 IR 树
    c.caption(70, 665, "(c) 规范 JSON-IR（树视图）", limit=700)
    c.rect(60, 690, 1060, 650, fill="#FBFEFD", stroke=TEAL)
    c.panels.append(("(c) 面板", 60, 690, 1060, 650))
    c.box(440, 720, 300, 80, [Line("type: query", 32, 700, TEAL, "mono")],
          fill=TEAL_FILL, stroke=TEAL, sw=2.4, rx=10, pad_y=10)

    # 根节点 → 四个语义字段：上排直连，下排走两列之间的空档
    c.path("M 590 800 L 590 835 L 310 835 L 310 870", color=TEAL, sw=2.6, arrow=None)
    c.path("M 590 835 L 870 835 L 870 870", color=TEAL, sw=2.6, arrow=None)
    c.path("M 590 835 L 590 1130 L 310 1130 L 310 1160", color=TEAL, sw=2.6, arrow=None)
    c.path("M 590 1130 L 870 1130 L 870 1160", color=TEAL, sw=2.6, arrow=None)

    node = dict(fill=WHITE, stroke=TEAL, sw=2.4, rx=10, pad_x=18, pad_y=14, align="left")
    c.box(95, 870, 430, 200, [
        Line("select", 30, 700, TEAL, "mono"),
        Line("column: schools.School", 25, 400, INK, "mono"),
    ], **node)
    c.box(655, 870, 430, 200, [
        Line("from: join (inner)", 30, 700, TEAL, "mono"),
        Line("left:  frpm AS T1", 25, 400, INK, "mono"),
        Line("right: schools AS T2", 25, 400, INK, "mono"),
        Line("on: frpm.CDSCode", 25, 400, INK, "mono"),
        Line("  = schools.CDSCode", 25, 400, INK, "mono"),
    ], **node)
    c.box(95, 1160, 430, 140, [
        Line("where: compare (=)", 30, 700, TEAL, "mono"),
        Line("schools.DOC = 31", 25, 400, INK, "mono"),
    ], **node)
    c.box(655, 1160, 430, 140, [
        Line("order_by · limit", 30, 700, TEAL, "mono"),
        Line('frpm."Enrollment (K-12)"', 25, 400, INK, "mono"),
        Line("desc · limit: 1", 25, 400, INK, "mono"),
    ], **node)

    # (d) 编译结果：compiler.py 对该 IR 的实际输出（SQL Server），橙色行为方言改写
    c.caption(1250, 665, "(d) 确定性编译到 SQL Server", limit=490)
    c.rect(1240, 690, 500, 650, fill=ORANGE_FILL, stroke=ORANGE)
    c.panels.append(("(d) 面板", 1240, 690, 500, 650))
    c.block([
        Line("SELECT T2.School", 29, 400, INK, "mono"),
        Line("FROM frpm AS T1", 29, 400, INK, "mono"),
        Line("INNER JOIN schools AS T2", 29, 400, INK, "mono"),
        Line("  ON T1.CDSCode", 29, 400, INK, "mono"),
        Line("   = T2.CDSCode", 29, 400, INK, "mono"),
        Line("WHERE T2.DOC = 31", 29, 400, INK, "mono"),
        Line("ORDER BY", 29, 400, INK, "mono"),
        Line("  T1.[Enrollment (K-12)]", 29, 700, ORANGE, "mono"),
        Line("  DESC", 29, 400, INK, "mono"),
        Line("OFFSET 0 ROWS", 29, 700, ORANGE, "mono"),
        Line("FETCH NEXT 1 ROWS ONLY", 29, 700, ORANGE, "mono"),
    ], 1280, 715, 420, 440, align="left", where="(d) SQL")
    c.block([
        Line("橙色为编译器所做的方言改写：", 26, 400, MUTED),
        Line("含空格的标识符加方括号，", 26, 400, MUTED),
        Line("LIMIT 改写为 OFFSET…FETCH。", 26, 400, MUTED),
    ], 1280, 1185, 420, 120, align="left", where="(d) 注")
    c.arrow(1120, 1015, 1240, 1015, color=ORANGE, arrow="orange")

    # 底部：IR 的三条设计原则
    widths = []
    labels = [
        ("闭集终结符（77）", TEAL, TEAL_FILL),
        ("编码唯一", TEAL, TEAL_FILL),
        ("保留真实标识符", TEAL, TEAL_FILL),
        ("零 SQL 原文透传", TEAL, TEAL_FILL),
    ]
    for text, _, _ in labels:
        widths.append(measure(text, 28) + 48)
    gap = (1680 - sum(widths)) / (len(widths) - 1)
    cursor = 60
    for (text, stroke, fill), w in zip(labels, widths):
        c.badge(cursor + w / 2, 1400, text, size=28, fill=fill, stroke=stroke)
        cursor += w + gap

    c.note(60, 1490,
           "语义对齐：投影 → select；连接 → from；筛选条件 → where；排序与截断 → order_by、limit。",
           size=28, limit=1680)
    c.save()


# ---------------------------------------------------------------- 图 3

def figure3() -> None:
    c = Canvas(1800, 1530, "fig5_governance_oracle")

    # (a) 改写型策略
    c.caption(60, 62, "(a) 改写型策略：以受限视图语义构造与实施路线无关的执行式判据",
              size=37, limit=1680)
    c.box(60, 272, 340, 200, [
        Line("原查询 Q", 31, 700),
        Line("原数据库 D", 31, 700),
        Line("治理策略 P", 31, 700),
    ], fill=GRAY_FILL, name="输入")

    c.note(470, 128, "参考路径", size=28, color=TEAL)
    c.box(470, 145, 520, 185, [
        Line("构造受限数据库 D_P", 31, 700, TEAL),
        Line("以同名临时视图遮蔽原表", 26),
        Line("行级过滤 / 列脱敏写入视图", 26),
    ], fill=TEAL_FILL, stroke=TEAL, name="R1")
    c.box(1060, 145, 380, 185, [
        Line("执行原查询", 29, 700, TEAL),
        Line("R = Q(D_P)", 32, 700, TEAL, "mono"),
        Line("参考多重集", 26),
    ], fill=TEAL_FILL, stroke=TEAL, name="R2")

    c.note(470, 383, "被测路径", size=28, color=BLUE)
    c.box(470, 400, 520, 220, [
        Line("实施路线 R_i", 31, 700, BLUE),
        Line("R1 正则 · R1S 保守失败", 26),
        Line("R2 SQL AST · R3 IR（本文）", 26),
        Line("按策略 P 改写：Q → Q′", 27),
    ], fill=BLUE_FILL, stroke=BLUE, name="T1")
    c.box(1060, 400, 380, 220, [
        Line("在原数据库执行", 29, 700, BLUE),
        Line("G = Q′(D)", 32, 700, BLUE, "mono"),
        Line("被测多重集", 26),
    ], fill=BLUE_FILL, stroke=BLUE, name="T2")

    c.path("M 400 372 L 435 372 L 435 237 L 470 237", color=TEAL, arrow="teal")
    c.path("M 435 372 L 435 510 L 470 510", color=BLUE, arrow="blue")
    c.arrow(990, 237, 1060, 237, color=TEAL, arrow="teal")
    c.arrow(990, 510, 1060, 510, color=BLUE, arrow="blue")

    # 两条路径汇入判定块，纵向通道位于所有图框右侧
    c.path("M 1440 237 L 1520 237 L 1520 700", color=TEAL, arrow="teal")
    c.path("M 1440 510 L 1620 510 L 1620 700", color=BLUE, arrow="blue")
    c.line_label(1480, 200, "R", size=28, color=TEAL)
    c.line_label(1530, 473, "G", size=28, color=BLUE)

    c.rect(60, 700, 1680, 280, fill=WHITE, stroke=LINE, sw=3.4, rx=16)
    c.panels.append(("判定块", 60, 700, 1680, 280))
    c.block([Line("多重集差判定（与实施路线无关）", 34, 700, INK)],
            60, 712, 1680, 48, where="判定标题")
    c.box(105, 790, 505, 130, [
        Line("G − R ≠ ∅", 31, 700, RED, "mono"),
        Line("泄漏：返回策略不允许的行", 26, 400, RED),
    ], fill=RED_FILL, stroke=RED, sw=2.4, rx=10, pad_y=12)
    c.box(650, 790, 505, 130, [
        Line("G − R = ∅ , R − G ≠ ∅", 31, 700, ORANGE, "mono"),
        Line("过度限制：可用性问题", 26, 400, ORANGE),
    ], fill=ORANGE_FILL, stroke=ORANGE, sw=2.4, rx=10, pad_y=12)
    c.box(1195, 790, 505, 130, [
        Line("G = R", 31, 700, TEAL, "mono"),
        Line("正确：与受限视图语义一致", 26, 400, TEAL),
    ], fill=TEAL_FILL, stroke=TEAL, sw=2.4, rx=10, pad_y=12)
    c.note(105, 955,
           "泄漏与过度限制不对称，前者是安全事故；比较对象为多重集，含 ORDER BY 的查询另比较行序。",
           size=26, limit=1590)

    # 有效样本对筛选
    c.rect(60, 1020, 1680, 140, fill=GRAY_FILL, stroke="#8E98AB", sw=2.4, rx=12)
    c.panels.append(("筛选带", 60, 1020, 1680, 140))
    c.caption(105, 1075, "有效样本对筛选", size=30, limit=400)
    c.note(105, 1125,
           "先计算无策略基线 U = Q(D)；仅当 R ≠ U 时该样本对才进入主表统计。",
           size=26, limit=960)
    c.badge(1250, 1090, "R ≠ U：纳入", size=26, fill=TEAL_FILL, stroke=TEAL)
    c.badge(1560, 1090, "R = U：剔除", size=26, fill=WHITE, stroke=LINE)

    # (b) 拒绝型策略
    c.caption(60, 1232, "(b) 拒绝型策略：以空模式克隆上的名字解析作为可执行判据",
              size=37, limit=1680)
    c.box(60, 1260, 420, 180, [
        Line("构造空模式克隆", 30, 700, ORANGE),
        Line("按策略删除被禁的表与列", 26),
    ], fill=ORANGE_FILL, stroke=ORANGE, name="B1")
    c.box(530, 1260, 380, 180, [
        Line("对原查询 Q 预编译", 30, 700),
        Line("不执行、不返回数据", 26),
        Line("由 SQLite 完成名字解析", 26),
    ], fill=GRAY_FILL, name="B2")
    c.box(960, 1260, 780, 80, [
        Line("预编译失败 ＝ 引用了被禁对象 ＝ 正确拒绝", 28, 700, RED),
    ], fill=RED_FILL, stroke=RED, sw=2.4, rx=10, pad_y=10, name="B3")
    c.box(960, 1360, 780, 80, [
        Line("预编译成功 ＝ 未引用被禁对象 ＝ 正确放行", 28, 700, TEAL),
    ], fill=TEAL_FILL, stroke=TEAL, sw=2.4, rx=10, pad_y=10, name="B4")
    c.arrow(480, 1350, 530, 1350, color=ORANGE, arrow="orange")
    c.path("M 910 1350 L 935 1350", arrow=None)
    c.path("M 935 1300 L 935 1400", arrow=None)
    c.arrow(935, 1300, 960, 1300, arrow="line")
    c.arrow(935, 1400, 960, 1400, arrow="line")

    c.note(60, 1495,
           "该判据可捕获别名限定的引用、IN (SELECT …) 内部的引用，以及 WHERE 1=0 死分支中的引用。",
           size=27, limit=1680)
    c.save()


def main() -> None:
    print("生成投稿级配图：")
    figure1()
    figure2()
    figure3()


if __name__ == "__main__":
    main()
