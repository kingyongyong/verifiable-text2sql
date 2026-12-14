"""生成论文图 1、图 2、图 5（示意图）的投稿级 SVG 与高清 PNG，并提供全部 6 张图共用的视觉规范。

v10 起按《计算机科学》官网“常用资料下载”中的《图形规范要求》与《体例格式》统一
（plot_data_figures.py 的图 3、图 4、图 6 也从这里取值）：
1. 黑白印刷：不用彩色。类别靠灰度深浅、纹理（45°/135° 斜线、点、交叉线）或形状（实心圆/空心方块）区分。
   图框一律白底，只有带特殊含义的对象加灰底：浅灰 = IR（本文的核心对象）与方言改写，中灰 = 失败 / 泄漏。
2. 文字：汉字用仿宋（规范要求仿宋_GB2312，本机未预装，用字形相同的 Windows 仿宋 simfang.ttf），
   西文用 Times New Roman，数学变量斜体（文本中以 $…$ 标记，$ 内字母取斜体，_x 或 _{xy} 为下标）。
   字号一律 6.5 磅（小六），框标题加粗；不自动缩小，放不下即告警，由调整版面解决。
3. 线条：0.5 磅黑色（图框、连线、坐标轴、误差线）；网格、条形描边、纹理 0.3 磅。
   箭头只有一种：最小号实心三角（对应 Visio 的 04 号箭头）；虚线只表示回路。
4. 印刷尺寸：画布宽 1800 单位，在 Word 中占 14 cm（通栏，规范允许 13～14 cm），故 1 磅 = PT 单位（约 4.54）。

文字宽度用 Pillow 加载 Edge 渲染时实际使用的同一批字体逐字符度量。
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

FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
FONT_FILES = {  # (是否汉字, 加粗, 斜体) → 字体文件；仿宋没有粗体字形，浏览器做合成加粗，字宽不变
    (False, False, False): "times.ttf",
    (False, True, False): "timesbd.ttf",
    (False, False, True): "timesi.ttf",
    (False, True, True): "timesbi.ttf",
    (True, False, False): "simfang.ttf",
}
FONT_STACK = "'Times New Roman', FangSong, 仿宋, STFangsong, serif"
REF_SIZE = 100  # 以 100 px 度量一次后按比例换算，避免反复加载字体
SUB_SCALE = 0.7  # 下标字号比例

_font_cache: dict[str, ImageFont.FreeTypeFont] = {}
_char_cache: dict[tuple[str, str], float] = {}


def _is_wide(ch: str) -> bool:
    """CJK 及全角标点：Times New Roman 没有这些字形，浏览器回退到仿宋。"""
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


def _char_width(ch: str, bold: bool, italic: bool) -> float:
    wide = _is_wide(ch)
    name = FONT_FILES[(True, False, False)] if wide else FONT_FILES[(False, bold, italic)]
    key = (name, ch)
    if key not in _char_cache:
        if name not in _font_cache:
            _font_cache[name] = ImageFont.truetype(str(FONT_DIR / name), REF_SIZE)
        _char_cache[key] = _font_cache[name].getlength(ch)
    return _char_cache[key]


@dataclass
class Run:
    text: str
    italic: bool = False
    sub: bool = False


def parse(text: str) -> list[Run]:
    """把 $…$ 数学标记拆成若干段：$ 内的拉丁字母为斜体，_x / _{xy} 为下标。"""
    runs: list[Run] = []
    math, i = False, 0

    def push(ch: str, italic: bool, sub: bool) -> None:
        if runs and runs[-1].italic == italic and runs[-1].sub == sub:
            runs[-1].text += ch
        else:
            runs.append(Run(ch, italic, sub))

    while i < len(text):
        ch = text[i]
        if ch == "$":
            math = not math
            i += 1
            continue
        if math and ch == "_" and i + 1 < len(text):
            if text[i + 1] == "{":
                j = text.index("}", i)
                sub, i = text[i + 2:j], j + 1
            else:
                sub, i = text[i + 1], i + 2
            for c in sub:
                push(c, c.isascii() and c.isalpha(), True)
            continue
        push(ch, math and ch.isascii() and ch.isalpha(), False)
        i += 1
    return runs


def measure(text: str, size: float, bold: bool = False) -> float:
    """按浏览器的字体回退规则逐字符度量文本宽度（含数学标记）。"""
    total = 0.0
    for run in parse(text):
        scale = SUB_SCALE if run.sub else 1.0
        total += sum(_char_width(ch, bold, run.italic) for ch in run.text) * scale
    return total * size / REF_SIZE


def _tspans(text: str, size: float) -> str:
    """把数学标记转成 SVG tspan：斜体用 font-style，下标用缩小字号加 dy 下移。"""
    out, shift = [], 0.0
    for run in parse(text):
        attrs = []
        if run.italic:
            attrs.append('font-style="italic"')
        target = size * 0.28 if run.sub else 0.0
        if abs(target - shift) > 1e-6:
            attrs.append(f'dy="{target - shift:.2f}"')
            shift = target
        if run.sub:
            attrs.append(f'font-size="{size * SUB_SCALE:.2f}"')
        body = escape(run.text)
        out.append(f'<tspan {" ".join(attrs)}>{body}</tspan>' if attrs else body)
    return "".join(out)


# ---------------------------------------------------------------- 统一视觉规范

CANVAS_W = 1800
PT = CANVAS_W / (14 / 2.54 * 72)      # 1 磅对应的画布单位（14 cm 通栏）

FS = 6.5 * PT                         # 全部文字：小六
FS_TITLE = FS_BODY = FS_NOTE = FS     # 保留三个名字，便于区分用途；字号相同，标题靠加粗区分
SW = 0.5 * PT                         # 图框、连线、坐标轴、误差线
SW_THIN = 0.3 * PT                    # 网格、条形描边、纹理
RX = 1.5 * PT                         # 图框圆角
LINE_HEIGHT = 1.42
MARGIN = 60                           # 画布左右留白

INK = LINE = "#000000"
GRID = "#BFBFBF"
WHITE = "#FFFFFF"
GRAY_LIGHT = "#E0E0E0"                # 浅灰：IR、方言改写、条形图的“结果不符”以外的强调
GRAY_MID = "#B3B3B3"                  # 中灰：失败 / 泄漏 / 结果不符
GRAY_DARK = "#4D4D4D"                 # 深灰：条形图中的列名幻觉、泄漏（其上文字用白色）

# 条形图的类别纹理（图 3、图 6 共用）：45° 斜线、135° 斜线、点、交叉线，均为黑色
PATTERNS = (
    f'<pattern id="p-hatch45" width="11" height="11" patternUnits="userSpaceOnUse" '
    f'patternTransform="rotate(45)"><rect width="11" height="11" fill="{WHITE}"/>'
    f'<rect width="{SW * 0.8:.2f}" height="11" fill="{INK}"/></pattern>'
    f'<pattern id="p-hatch135" width="11" height="11" patternUnits="userSpaceOnUse" '
    f'patternTransform="rotate(135)"><rect width="11" height="11" fill="{WHITE}"/>'
    f'<rect width="{SW * 0.8:.2f}" height="11" fill="{INK}"/></pattern>'
    f'<pattern id="p-dots" width="11" height="11" patternUnits="userSpaceOnUse">'
    f'<rect width="11" height="11" fill="{WHITE}"/><circle cx="5.5" cy="5.5" r="1.8" fill="{INK}"/></pattern>'
    f'<pattern id="p-cross" width="13" height="13" patternUnits="userSpaceOnUse">'
    f'<rect width="13" height="13" fill="{WHITE}"/>'
    f'<path d="M0,0 L13,13 M13,0 L0,13" stroke="{INK}" stroke-width="{SW_THIN:.2f}"/></pattern>'
)

# 图框样式：(填充, 描边)
STYLE = {
    "plain": (WHITE, LINE),
    "key": (GRAY_LIGHT, LINE),        # IR：本文的核心对象
    "fail": (GRAY_MID, LINE),         # 失败 / 泄漏 / 拒绝
}


@dataclass
class Line:
    """一行文字：kind 取 title / body / note；title 加粗，其余常规。highlight 为浅灰底标记。"""

    text: str
    kind: str = "body"
    color: str | None = None
    weight: int | None = None
    highlight: bool = False

    @property
    def size(self) -> float:
        return FS

    @property
    def fill(self) -> str:
        return self.color or INK

    @property
    def bold(self) -> int:
        return self.weight or (700 if self.kind == "title" else 400)


def T(text: str, **kw) -> Line:
    return Line(text, "title", **kw)


def B(text: str, **kw) -> Line:
    return Line(text, "body", **kw)


def N(text: str, **kw) -> Line:
    return Line(text, "note", **kw)


@dataclass
class Canvas:
    width: int
    height: int
    name: str
    items: list[str] = field(default_factory=list)
    panels: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # 唯一的箭头：最小号实心三角（长 3.2 磅、宽 2.4 磅），黑色
        al, aw = 3.2 * PT, 2.4 * PT
        marker = (
            f'<marker id="arrow" markerWidth="{al + 1:.1f}" markerHeight="{aw:.1f}" '
            f'refX="{al:.1f}" refY="{aw / 2:.1f}" orient="auto" markerUnits="userSpaceOnUse">'
            f'<path d="M0,0 L{al:.1f},{aw / 2:.1f} L0,{aw:.1f} Z" fill="{LINE}"/></marker>'
        )
        self.items += [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}">',
            f"<defs>{marker}{PATTERNS}</defs>",
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    # ------------------------------------------------------------ 基础图元

    def rect(self, x, y, w, h, *, fill=WHITE, stroke=LINE, sw=SW, rx=RX, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"{ds}/>'
        )

    def line(self, x1, y1, x2, y2, *, color=LINE, sw=SW, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{sw:.2f}"{ds}/>'
        )

    def path(self, d, *, sw=SW, arrow=True, dash=None):
        marker = ' marker-end="url(#arrow)"' if arrow else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<path d="{d}" stroke="{LINE}" stroke-width="{sw:.2f}" fill="none" '
            f'stroke-linejoin="round"{marker}{ds}/>'
        )

    def arrow(self, x1, y1, x2, y2, **kw):
        self.path(f"M {x1} {y1} L {x2} {y2}", **kw)

    def text(self, x, y, text, size=FS, *, color=INK, weight=400, anchor="start"):
        # xml:space="preserve" 保住 SQL 的行首缩进，否则 SVG 会折叠前导空白
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" xml:space="preserve" text-anchor="{anchor}" '
            f'fill="{color}" font-family="{FONT_STACK}" font-size="{size:.2f}" '
            f'font-weight="{weight}">{_tspans(text, size)}</text>'
        )

    def label(self, x, y, line: Line, *, anchor="start", limit=None, where="label"):
        """单行文字（基线 y）；超出 limit 宽度时告警而不缩小。"""
        if limit is not None:
            w = measure(line.text, line.size, line.bold >= 700)
            if w > limit + 0.5:
                self.warnings.append(f"{where}: “{line.text}” 宽 {w:.0f} > {limit:.0f}")
        self.text(x, y, line.text, line.size, color=line.fill, weight=line.bold, anchor=anchor)

    # ------------------------------------------------------------ 定字号排版

    def block(self, lines: list[Line], x, y, w, h, *, align="center", where="block") -> None:
        """在矩形内按固定字号排版一组文字，垂直居中；放不下时告警。"""
        widths = [measure(line.text, line.size, line.bold >= 700) for line in lines]
        for line, lw in zip(lines, widths):
            if lw > w + 0.5:
                self.warnings.append(f"{where}: “{line.text}” 宽 {lw:.0f} > {w:.0f}")
        total = sum(line.size for line in lines) * LINE_HEIGHT
        if total > h + 0.5:
            self.warnings.append(f"{where}: 文字高 {total:.0f} > {h:.0f}")
        cursor = y + (h - total) / 2
        for line, lw in zip(lines, widths):
            cursor += line.size * LINE_HEIGHT
            baseline = cursor - line.size * LINE_HEIGHT * 0.30
            if line.highlight:
                hx = x + w / 2 - lw / 2 if align == "center" else x
                lead = len(line.text) - len(line.text.lstrip(" "))
                skip = measure(" " * lead, line.size) if align != "center" else 0
                self.rect(hx + skip - 4, baseline - line.size * 0.86, lw - skip + 8, line.size * 1.16,
                          fill=GRAY_LIGHT, stroke=GRAY_LIGHT, sw=0, rx=0)
            if align == "center":
                self.text(x + w / 2, baseline, line.text, line.size, color=line.fill,
                          weight=line.bold, anchor="middle")
            else:
                self.text(x, baseline, line.text, line.size, color=line.fill,
                          weight=line.bold, anchor="start")

    def box(self, x, y, w, h, lines: list[Line], *, style="plain", pad_x=22, pad_y=14,
            align="center", name=None, dash=None) -> None:
        fill, stroke = STYLE[style]
        self.rect(x, y, w, h, fill=fill, stroke=stroke, dash=dash)
        self.block(lines, x + pad_x, y + pad_y, w - 2 * pad_x, h - 2 * pad_y,
                   align=align, where=name or lines[0].text)
        if name:
            self.panels.append((name, x, y, w, h))

    def panel(self, x, y, w, h, title: str | None = None, *, name=None, style="plain") -> None:
        """面板：白底容器 + 左上方标题（标题基线在面板上沿之上）。"""
        fill, stroke = STYLE[style]
        self.rect(x, y, w, h, fill=fill, stroke=stroke)
        if title:
            self.label(x + 4, y - 14, T(title), limit=w, where=f"面板标题 {title}")
        self.panels.append((name or title or "panel", x, y, w, h))

    def badge(self, cx, cy, text, *, style="plain"):
        w = measure(text, FS) + 2 * 22
        h = FS * 1.9
        fill, stroke = STYLE[style]
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=fill, stroke=stroke, rx=h / 2)
        self.text(cx, cy + FS * 0.35, text, FS, anchor="middle")
        return w

    def line_label(self, cx, cy, text):
        """画在连线上的标注：白底遮住线条。"""
        w = measure(text, FS) + 2 * 14
        h = FS * 1.6
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=WHITE, stroke=WHITE, sw=0, rx=0)
        self.text(cx, cy + FS * 0.35, text, FS, anchor="middle")
        return w

    def legend_swatch(self, x, y, fill, text) -> float:
        """图例项：10×7 磅图样 + 说明；返回占用宽度。"""
        sw_w, sw_h = 10 * PT, 7 * PT
        self.rect(x, y - sw_h / 2, sw_w, sw_h, fill=fill, stroke=LINE, sw=SW_THIN, rx=0)
        self.text(x + sw_w + 12, y + FS * 0.35, text, FS)
        return sw_w + 12 + measure(text, FS)

    # ------------------------------------------------------------ 校验与输出

    def check_panels(self) -> None:
        for n1, x1, y1, w1, h1 in self.panels:
            if x1 < 0 or y1 < 0 or x1 + w1 > self.width or y1 + h1 > self.height:
                self.warnings.append(f"{n1}: 超出画布")

    def save(self, png_width: int = 3000) -> None:
        self.check_panels()
        for warning in self.warnings:
            print(f"  [警告] {self.name}: {warning}")
        self.items.append("</svg>")
        svg_path = OUT / f"{self.name}.svg"
        png_path = OUT / f"{self.name}.png"
        svg_path.write_text("\n".join(self.items), encoding="utf-8")
        _render_png(svg_path, png_path, png_width, self.width, self.height)
        print(f"  {svg_path.name} / {png_path.name}  ({self.width}×{self.height}，"
              f"{14 * self.height / self.width:.1f} cm 高)")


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


# ---------------------------------------------------------------- 图 1：总体架构

def figure1() -> None:
    c = Canvas(CANVAS_W, 1150, "fig1_architecture")

    # 约束语法按库编译，自上方汇入生成阶段
    c.box(620, 40, 600, 170, [
        T("约束语法（JSON Schema）"),
        B("77 个闭集终结符"),
        B("按数据库编译 L1 → L2 → L3 → L4"),
    ], name="G 约束语法")
    c.arrow(920, 210, 920, 270)

    # 第一行：输入 → 受约束生成 → 规范 IR
    row1, h1 = 270, 260
    c.box(MARGIN, row1, 440, h1, [
        T("自然语言问题 $q$"),
        T("数据库模式 $S$"),
        N("拼接为提示模板"),
    ], name="A 输入")
    c.box(620, row1, 600, h1, [
        T("Qwen2.5-Coder-7B"),
        B("LoRA 微调 · 温度 0"),
        B("xgrammar 约束解码"),
        N("L1 结构 → L2 闭集 →"),
        N("L3 模式项 → L4 列—表绑定"),
    ], name="B 生成")
    c.box(1340, row1, 400, h1, [
        T("规范 JSON-IR"),
        B("真实表名 / 列名"),
        B("方言无关"),
        N("编码唯一"),
        N("零 SQL 原文透传"),
    ], style="key", name="C 中间表示")
    c.arrow(500, row1 + h1 / 2, 620, row1 + h1 / 2)
    c.arrow(1220, row1 + h1 / 2, 1340, row1 + h1 / 2)

    # 第二行：保证网关 → 确定性编译 → 目标方言输出
    row2, h2 = 690, 260
    # IR 下行进入保证网关：折线绕开两行图框，不与修复回路相交
    c.path(f"M 1540 {row1 + h1} L 1540 {row2 - 40} L 370 {row2 - 40} L 370 {row2}")
    c.line_label(955, row2 - 40, "IR 进入编译前保证网关")
    # 修复回路：从网关折返生成阶段，走更靠上的通道（虚线）
    c.path(f"M 150 {row2} L 150 {row1 + h1 + 50} L 700 {row1 + h1 + 50} L 700 {row1 + h1}",
           dash=f"{3 * PT:.0f},{2 * PT:.0f}")
    c.line_label(425, row1 + h1 + 50, "失败诊断回填（≤ 2 轮）")

    c.panel(MARGIN, row2, 660, h2, name="D 保证网关")
    c.block([T("编译前保证网关")], MARGIN, row2 + 8, 660, 50, where="D 标题")
    c.box(90, row2 + 74, 290, 160, [
        T("静态校验"), B("规范形 / 作用域"), B("聚合与分组覆盖"),
    ], pad_x=14, pad_y=12)
    c.box(430, row2 + 74, 260, 160, [
        T("治理算子"), B("行过滤 / 脱敏"), B("白名单 / 黑名单"),
    ], pad_x=14, pad_y=12)
    c.arrow(380, row2 + 154, 430, row2 + 154)

    c.box(780, row2, 420, h2, [
        T("确定性多方言编译器"),
        B("递归下降 · 输出唯一"),
        B("无等价写法则显式报错"),
    ], name="E 编译器")
    c.box(1270, row2, 470, h2, [
        T("目标方言 SQL"),
        B("SQLite · MySQL"),
        B("PostgreSQL · SQL Server"),
        N("目标方言后移"),
    ], name="F 输出")
    c.arrow(720, row2 + h2 / 2, 780, row2 + h2 / 2)
    c.arrow(1200, row2 + h2 / 2, 1270, row2 + h2 / 2)

    # 拒绝分支：编译前终止
    c.arrow(390, row2 + h2, 390, row2 + h2 + 60)
    c.box(MARGIN, row2 + h2 + 60, 720, 120, [
        T("拒绝型策略 / 校验失败"),
        B("fail closed：编译前终止，不产出 SQL"),
    ], style="fail", name="拒绝分支")
    c.save()


# ---------------------------------------------------------------- 图 2：同一查询的四种表示

def figure2() -> None:
    c = Canvas(CANVAS_W, 1540, "fig2_ir_example")

    # (a) 自然语言与模式：示例取自 BIRD 开发集第 46 题（california_schools）
    ax, ay, aw, ah = MARGIN, 90, 780, 440
    c.panel(ax, ay, aw, ah, "(a) 自然语言问题与数据库模式")
    c.block([
        T("1～12 年级在读人数最多的"),
        T("州立特殊学校是哪所？"),
        N("外部知识：州立特殊学校指 DOC = 31"),
    ], ax + 30, ay + 18, aw - 60, 150, align="left", where="(a) 问题")
    c.label(ax + 30, ay + 214, N("相关数据库模式"))
    c.box(ax + 30, ay + 236, 300, 176, [
        T("schools"), B("School · DOC"), B("CDSCode"),
    ], pad_x=14)
    c.box(ax + 370, ay + 236, 380, 176, [
        T("frpm"), B("CDSCode"), B("Enrollment (K-12)"),
    ], pad_x=14)

    # (b) gold SQL
    bx, bw = 920, 820
    c.panel(bx, ay, bw, ah, "(b) gold SQL（SQLite）")
    c.block([
        B("SELECT T2.School"),
        B("FROM frpm AS T1"),
        B("INNER JOIN schools AS T2"),
        B("    ON T1.CDSCode = T2.CDSCode"),
        B("WHERE T2.DOC = 31"),
        B("ORDER BY T1.`Enrollment (K-12)` DESC"),
        B("LIMIT 1"),
    ], bx + 36, ay + 20, bw - 72, 330, align="left", where="(b) SQL")
    c.label(bx + 36, ay + ah - 34, N("SQL 同时承载查询语义与目标方言形式，二者未解耦"),
            limit=bw - 72)
    c.arrow(ax + aw, ay + ah / 2, bx, ay + ah / 2)

    # (b) → (c)：折线避开两个面板标题
    cy0 = 700
    c.path(f"M 1330 {ay + ah} L 1330 {ay + ah + 50} L 800 {ay + ah + 50} L 800 {cy0}")
    c.line_label(1065, ay + ah + 50, "SQL → 规范 IR")

    # (c) 规范 IR 树
    cx, cw, ch = MARGIN, 1040, 670
    c.panel(cx, cy0, cw, ch, "(c) 规范 JSON-IR（树视图）")
    root_x, root_w = cx + 380, 300
    c.box(root_x, cy0 + 30, root_w, 76, [T("type: query")], style="key", pad_y=8)
    rx_mid = root_x + root_w / 2
    lx_mid, rxx_mid = cx + 250, cx + 790
    r1, r1h, r2, r2h = cy0 + 166, 250, cy0 + 466, 176
    bus1, bus2 = cy0 + 136, cy0 + 441
    for d in (f"M {rx_mid} {cy0 + 106} L {rx_mid} {bus1} L {lx_mid} {bus1} L {lx_mid} {r1}",
              f"M {rx_mid} {bus1} L {rxx_mid} {bus1} L {rxx_mid} {r1}",
              f"M {rx_mid} {bus1} L {rx_mid} {bus2} L {lx_mid} {bus2} L {lx_mid} {r2}",
              f"M {rx_mid} {bus2} L {rxx_mid} {bus2} L {rxx_mid} {r2}"):
        c.path(d, arrow=False)
    node = dict(pad_x=20, pad_y=14, align="left")
    nw = 470
    c.box(lx_mid - nw / 2, r1, nw, r1h, [
        T("select"), B("column: schools.School"),
    ], **node)
    c.box(rxx_mid - nw / 2, r1, nw, r1h, [
        T("from: join (inner)"),
        B("left: frpm AS T1"),
        B("right: schools AS T2"),
        B("on: frpm.CDSCode"),
        B("    = schools.CDSCode"),
    ], **node)
    c.box(lx_mid - nw / 2, r2, nw, r2h, [
        T("where: compare (=)"), B("schools.DOC = 31"),
    ], **node)
    c.box(rxx_mid - nw / 2, r2, nw, r2h, [
        T("order_by · limit"),
        B('frpm."Enrollment (K-12)"'),
        B("desc · limit: 1"),
    ], **node)

    # (d) 编译结果：compiler.py 对该 IR 的实际输出（SQL Server），灰底加粗行为方言改写
    dx, dw = 1180, 560
    c.panel(dx, cy0, dw, ch, "(d) 确定性编译到 SQL Server")
    hl = dict(weight=700, highlight=True)
    c.block([
        B("SELECT T2.School"),
        B("FROM frpm AS T1"),
        B("INNER JOIN schools AS T2"),
        B("    ON T1.CDSCode"),
        B("        = T2.CDSCode"),
        B("WHERE T2.DOC = 31"),
        B("ORDER BY"),
        B("    T1.[Enrollment (K-12)]", **hl),
        B("    DESC"),
        B("OFFSET 0 ROWS", **hl),
        B("FETCH NEXT 1 ROWS ONLY", **hl),
    ], dx + 30, cy0 + 20, dw - 60, 490, align="left", where="(d) SQL")
    c.block([
        N("灰底加粗为编译器所做的方言改写："),
        N("含空格的标识符加方括号，"),
        N("LIMIT 改写为 OFFSET…FETCH。"),
    ], dx + 30, cy0 + 520, dw - 60, 130, align="left", where="(d) 注")
    c.arrow(cx + cw, cy0 + ch / 2, dx, cy0 + ch / 2)

    # 底部：IR 的设计原则
    labels = ["闭集终结符（77）", "编码唯一", "保留真实标识符", "零 SQL 原文透传"]
    widths = [measure(t, FS) + 44 for t in labels]
    gap = (CANVAS_W - 2 * MARGIN - sum(widths)) / (len(widths) - 1)
    cursor = MARGIN
    for text, w in zip(labels, widths):
        c.badge(cursor + w / 2, 1440, text)
        cursor += w + gap
    c.label(MARGIN, 1516,
            N("语义对齐：投影 → select；连接 → from；筛选条件 → where；排序与截断 → order_by、limit。"),
            limit=CANVAS_W - 2 * MARGIN)
    c.save()


# ---------------------------------------------------------------- 图 5：治理原语的可执行判据

def figure5() -> None:
    c = Canvas(CANVAS_W, 1500, "fig5_governance_oracle")

    # (a) 改写型策略
    c.label(MARGIN, 52, T("(a) 改写型策略：以受限视图语义构造与实施路线无关的执行式判据"),
            limit=CANVAS_W - 2 * MARGIN)
    c.box(MARGIN, 250, 340, 200, [T("原查询 $Q$"), T("原数据库 $D$"), T("治理策略 $P$")],
          name="输入")

    c.label(470, 112, N("参考路径"))
    c.box(470, 128, 520, 180, [
        T("构造受限数据库 $D_P$"), B("以同名临时视图遮蔽原表"), B("行级过滤 / 列脱敏写入视图"),
    ], name="R1")
    c.box(1060, 128, 380, 180, [
        T("执行原查询"), B("$R = Q(D_P)$"), B("参考多重集"),
    ], name="R2")

    c.label(470, 372, N("被测路径"))
    c.box(470, 388, 520, 220, [
        T("实施路线 R1～R3"),
        B("R1 正则 · R1S 保守失败"),
        B("R2 SQL AST · R3 IR（本文）"),
        B("按策略 $P$ 改写：$Q$ → $Q$′"),
    ], name="T1")
    c.box(1060, 388, 380, 220, [
        T("在原数据库执行"), B("$G = Q$′$(D)$"), B("被测多重集"),
    ], name="T2")

    c.path("M 400 350 L 435 350 L 435 218 L 470 218")
    c.path("M 435 350 L 435 498 L 470 498")
    c.arrow(990, 218, 1060, 218)
    c.arrow(990, 498, 1060, 498)

    # 两条路径汇入判定块，纵向通道位于所有图框右侧
    top_j = 680
    c.path(f"M 1440 218 L 1530 218 L 1530 {top_j}")
    c.path(f"M 1440 498 L 1640 498 L 1640 {top_j}")
    c.label(1546, 262, B("$R$"))
    c.label(1656, 542, B("$G$"))

    c.panel(MARGIN, top_j, 1680, 290, name="判定块")
    c.block([T("多重集差判定（与实施路线无关）")], MARGIN, top_j + 10, 1680, 50, where="判定标题")
    vy, vw, vh = top_j + 76, 505, 130
    c.box(105, vy, vw, vh, [B("$G − R ≠$ ∅"), B("泄漏：返回策略不允许的行")], style="fail")
    c.box(650, vy, vw, vh, [B("$G − R =$ ∅，$R − G ≠$ ∅"), B("过度限制：可用性问题")])
    c.box(1195, vy, vw, vh, [B("$G = R$"), B("正确：与受限视图语义一致")])
    c.label(105, top_j + 252,
            N("泄漏与过度限制不对称，前者是安全事故；比较对象为多重集，含 ORDER BY 的查询另比较行序。"),
            limit=1590)

    # 有效样本对筛选
    fy = top_j + 320
    c.panel(MARGIN, fy, 1680, 140, name="筛选带")
    c.label(105, fy + 56, T("有效样本对筛选"))
    c.label(105, fy + 104, N("先计算无策略基线 $U = Q(D)$；仅当 $R ≠ U$ 时该样本对才进入主表统计。"),
            limit=980)
    c.badge(1250, fy + 70, "$R ≠ U$：纳入")
    c.badge(1560, fy + 70, "$R = U$：剔除")

    # (b) 拒绝型策略
    by = fy + 230
    c.label(MARGIN, by - 28, T("(b) 拒绝型策略：以空模式克隆上的名字解析作为可执行判据"),
            limit=CANVAS_W - 2 * MARGIN)
    c.box(MARGIN, by, 420, 180, [T("构造空模式克隆"), B("按策略删除被禁的表与列")], name="B1")
    c.box(530, by, 380, 180, [
        T("对原查询 $Q$ 预编译"), B("不执行、不返回数据"), B("由 SQLite 完成名字解析"),
    ], name="B2", pad_x=16)
    c.box(960, by, 780, 80, [B("预编译失败 ＝ 引用了被禁对象 ＝ 正确拒绝")], name="B3")
    c.box(960, by + 100, 780, 80, [B("预编译成功 ＝ 未引用被禁对象 ＝ 正确放行")], name="B4")
    c.arrow(480, by + 90, 530, by + 90)
    c.path(f"M 910 {by + 90} L 935 {by + 90}", arrow=False)
    c.path(f"M 935 {by + 40} L 935 {by + 140}", arrow=False)
    c.arrow(935, by + 40, 960, by + 40)
    c.arrow(935, by + 140, 960, by + 140)

    c.label(MARGIN, by + 236,
            N("该判据可捕获别名限定的引用、IN (SELECT …) 内部的引用，以及 WHERE 1=0 死分支中的引用。"),
            limit=CANVAS_W - 2 * MARGIN)
    c.save()


def main() -> None:
    print("生成示意图：")
    figure1()
    figure2()
    figure5()


if __name__ == "__main__":
    main()
