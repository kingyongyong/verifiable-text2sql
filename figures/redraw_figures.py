"""生成论文图 1、图 2、图 5（示意图）的 SVG 与 PNG，并提供全部 6 张图共用的视觉规范。

每张图写出 SVG（图形定义）与 PNG。稿件使用由 SVG 转成的矢量图；PNG 只作预览和幻灯片用，
因为 Word 导出 PDF 时会把位图统一降到 200 dpi，6.5 磅的字会发虚。

视觉规范按《计算机科学》官网《图形规范要求》与《体例格式》（plot_data_figures.py 也从这里取值）：
1. 黑白印刷：不用彩色。类别靠灰度深浅、线条纹理（斜线、横线、交叉线）或形状（实心圆/空心方块）区分。
   图框一律白底，只有带特殊含义的对象加灰底：浅灰 = IR 与方言改写，中灰 = 拒绝 / 泄漏。
2. 文字：汉字用仿宋（规范要求仿宋_GB2312，本机未预装，用字形相同的 Windows 仿宋 simfang.ttf），
   西文用 Times New Roman，数学变量斜体（文本中以 $…$ 标记，$ 内字母取斜体，_x 或 _{xy} 为下标）。
   字号一律 6.5 磅（小六），框标题加粗；不自动缩小，放不下即告警，由调整版面解决。
3. 线条：0.5 磅黑色（图框、连线、坐标轴、误差线）；网格、条形描边、纹理 0.3 磅。
   箭头只有一种：最小号实心三角（对应 Visio 的 04 号箭头）；虚线只表示回路。
   纹理由逐条线段画成（Canvas.hatch）：Visio 内置填充图案导出后会变成 32×32 的低清位图。
4. 印刷尺寸：画布宽 1800 单位，在 Word 中占 14 cm（通栏，规范允许 13～14 cm），故 1 磅 = PT 单位（约 4.54）。

文字宽度用 Pillow 加载 Edge 渲染时实际使用的同一批字体逐字符度量。
"""

from __future__ import annotations

import math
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
    math_mode, i = False, 0

    def push(ch: str, italic: bool, sub: bool) -> None:
        if runs and runs[-1].italic == italic and runs[-1].sub == sub:
            runs[-1].text += ch
        else:
            runs.append(Run(ch, italic, sub))

    while i < len(text):
        ch = text[i]
        if ch == "$":
            math_mode = not math_mode
            i += 1
            continue
        if math_mode and ch == "_" and i + 1 < len(text):
            if text[i + 1] == "{":
                j = text.index("}", i)
                sub, i = text[i + 2:j], j + 1
            else:
                sub, i = text[i + 1], i + 2
            for c in sub:
                push(c, c.isascii() and c.isalpha(), True)
            continue
        push(ch, math_mode and ch.isascii() and ch.isalpha(), False)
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
LH = FS * LINE_HEIGHT                 # 行距（单位）
MARGIN = 4                            # 画布左右留白：只留出描边的半个线宽，图形占满 14 cm

INK = LINE = "#000000"
GRID = "#BFBFBF"
WHITE = "#FFFFFF"
GRAY_LIGHT = "#E0E0E0"                # 浅灰：IR、方言改写
GRAY_MID = "#B3B3B3"                  # 中灰：拒绝 / 泄漏 / 结果不符
GRAY_DARK = "#4D4D4D"                 # 深灰：条形图中的列名幻觉、泄漏（其上文字用白色）

# 条形图的类别纹理（图 4、图 6 共用）：名称 → 线条方向；白底，0.3 磅黑线
HATCHES = {"hatch45": ("/",), "hatch135": ("\\",), "horizontal": ("-",), "cross": ("/", "\\")}
HATCH_STEP = 2.3 * PT                 # 相邻线条的垂直间距

# 图框样式：(填充, 描边)
STYLE = {
    "plain": (WHITE, LINE),
    "key": (GRAY_LIGHT, LINE),        # IR：本文的核心对象
    "fail": (GRAY_MID, LINE),         # 拒绝 / 泄漏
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


class _Group:
    def __init__(self, canvas: "Canvas"):
        self.c = canvas

    def __enter__(self) -> None:
        self.c.items.append("<g>")

    def __exit__(self, *exc) -> None:
        self.c.items.append("</g>")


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
            f"<defs>{marker}</defs>",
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
        self.path(f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}", **kw)

    def hatch(self, x, y, w, h, kind: str, *, sw=SW_THIN, step=HATCH_STEP) -> None:
        """在矩形内画线条纹理：逐条求出线段与矩形的交点，得到真正的矢量线。
        相位按全局坐标对齐，相邻的同类矩形纹理连续。"""
        segs: list[tuple[float, float, float, float]] = []
        for d in HATCHES[kind]:
            if d == "-":
                k = math.ceil((y + 0.5) / step)
                while k * step < y + h - 0.5:
                    segs.append((x, k * step, x + w, k * step))
                    k += 1
                continue
            s = step * math.sqrt(2)              # 斜线在横轴方向的间距
            if d == "/":                         # X + Y = c
                k = math.ceil((x + y) / s)
                while k * s < x + w + y + h:
                    c = k * s
                    xa, xb = max(x, c - (y + h)), min(x + w, c - y)
                    if xb - xa > 0.5:
                        segs.append((xa, c - xa, xb, c - xb))
                    k += 1
            else:                                # X − Y = c
                k = math.ceil((x - y - h) / s)
                while k * s < x + w - y:
                    c = k * s
                    xa, xb = max(x, c + y), min(x + w, c + y + h)
                    if xb - xa > 0.5:
                        segs.append((xa, xa - c, xb, xb - c))
                    k += 1
        if segs:
            d = " ".join(f"M {a:.1f} {b:.1f} L {c:.1f} {e:.1f}" for a, b, c, e in segs)
            self.path(d, sw=sw, arrow=False)

    def group(self) -> "_Group":
        """with c.group(): 其中的图元在 SVG 中归入一个 <g>，导出 Visio 时成为一个组合。"""
        return _Group(self)

    def filled(self, x, y, w, h, fill, *, sw=SW_THIN) -> None:
        """条形段或图例色块：fill 为颜色，或 HATCHES 中的纹理名（白底加线条）。"""
        if fill in HATCHES:
            self.rect(x, y, w, h, fill=WHITE, stroke=LINE, sw=sw, rx=0)
            self.hatch(x, y, w, h, fill, sw=sw)
        else:
            self.rect(x, y, w, h, fill=fill, stroke=LINE, sw=sw, rx=0)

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
                self.rect(hx + skip - 5, baseline - line.size * 0.90, lw - skip + 10, line.size * 1.22,
                          fill=GRAY_LIGHT, stroke=GRAY_LIGHT, sw=0, rx=0)
            if align == "center":
                self.text(x + w / 2, baseline, line.text, line.size, color=line.fill,
                          weight=line.bold, anchor="middle")
            else:
                self.text(x, baseline, line.text, line.size, color=line.fill,
                          weight=line.bold, anchor="start")

    def box(self, x, y, w, h, lines: list[Line], *, style="plain", pad_x=16, pad_y=10,
            align="center", name=None, dash=None) -> None:
        fill, stroke = STYLE[style]
        self.rect(x, y, w, h, fill=fill, stroke=stroke, dash=dash)
        if lines:
            self.block(lines, x + pad_x, y + pad_y, w - 2 * pad_x, h - 2 * pad_y,
                       align=align, where=name or lines[0].text)
        if name:
            self.panels.append((name, x, y, w, h))

    def panel(self, x, y, w, h, title: str | None = None, *, name=None, style="plain") -> None:
        """面板：白底容器 + 左上方标题（标题基线在面板上沿之上）。"""
        fill, stroke = STYLE[style]
        self.rect(x, y, w, h, fill=fill, stroke=stroke)
        if title:
            self.label(x + 2, y - 13, T(title), limit=w, where=f"面板标题 {title}")
        self.panels.append((name or title or "panel", x, y, w, h))

    def line_label(self, cx, cy, text):
        """画在连线上的标注：白底遮住线条。"""
        w = measure(text, FS) + 2 * 12
        h = FS * 1.5
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=WHITE, stroke=WHITE, sw=0, rx=0)
        self.text(cx, cy + FS * 0.35, text, FS, anchor="middle")
        return w

    def legend_swatch(self, x, y, fill, text) -> float:
        """图例项：11×7 磅图样 + 说明；返回占用宽度。"""
        sw_w, sw_h = 11 * PT, 7 * PT
        with self.group():
            self.filled(x, y - sw_h / 2, sw_w, sw_h, fill)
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


DASH = f"{3 * PT:.0f},{2 * PT:.0f}"


# ---------------------------------------------------------------- 图 1：总体架构

def figure1() -> None:
    """中间一行为主流程；上方为按数据库、按策略给定的外部输入；下方为诊断与修复回路。
    诊断在编译之后（含严格编译与试执行），与正文 3.5 节及 repair_loop.py 一致。"""
    top_h, gap1, main_h, gap2, diag_h = 150, 62, 200, 84, 112
    y_top = MARGIN
    y_main = y_top + top_h + gap1
    y_diag = y_main + main_h + gap2
    c = Canvas(CANVAS_W, int(y_diag + diag_h + MARGIN), "fig1_architecture")

    # 主流程：6 个图框等间距排成一行
    widths = [226, 280, 256, 278, 268, 262]
    gap = (CANVAS_W - 2 * MARGIN - sum(widths)) / 5
    xs = [MARGIN + sum(widths[:i]) + gap * i for i in range(6)]
    specs = [
        ("A 输入", "plain", [T("自然语言问题"), T("数据库模式"), B("拼接为提示")]),
        ("B 模型", "plain", [T("大语言模型"), B("Qwen2.5-Coder-7B"), B("LoRA 微调"), B("约束解码")]),
        ("C IR", "key", [T("JSON-IR"), B("词表封闭"), B("编码唯一"), B("保留真实标识符")]),
        ("D 治理", "plain", [T("治理算子（可选）"), B("改写 IR 树"), B("或拒绝查询")]),
        ("E 编译", "plain", [T("确定性编译器"), B("输出唯一"), B("无等价写法时报错")]),
        ("F 输出", "plain", [T("目标方言 SQL"), B("SQLite，MySQL"), B("PostgreSQL"), B("SQL Server")]),
    ]
    for (name, style, lines), x, w in zip(specs, xs, widths):
        c.box(x, y_main, w, main_h, lines, style=style, name=name)
    mid = y_main + main_h / 2
    for i in range(5):
        c.arrow(xs[i] + widths[i], mid, xs[i + 1], mid)
    cx = [x + w / 2 for x, w in zip(xs, widths)]

    # 上方：约束语法 → 模型；访问策略 → 治理算子
    gw = 610
    c.box(cx[1] - 0.44 * gw, y_top, gw, top_h, [
        T("按数据库生成的约束语法"),
        B("L1 JSON 结构；L2 终结符闭集；"),
        B("L3 表名与列名；L4 列—表绑定"),
    ], name="G 约束语法")
    c.arrow(cx[1], y_top + top_h, cx[1], y_main)
    pw = 424
    px = cx[3] - 0.5 * pw
    c.box(px, y_top, pw, top_h, [
        T("访问策略"),
        B("改写型：行级过滤、列脱敏"),
        B("拒绝型：表白名单、列黑名单"),
    ], name="P 策略")
    c.arrow(cx[3], y_top + top_h, cx[3], y_main)

    # 拒绝分支：由治理算子引出，不进入编译器
    rx0 = px + pw + 72
    rw = CANVAS_W - MARGIN - rx0
    c.box(rx0, y_top, rw, top_h, [T("拒绝"), B("引用被禁对象时终止，"), B("不生成 SQL")], style="fail", name="拒绝")
    bend, out_x = y_top + top_h + gap1 / 2, xs[3] + widths[3] - 34
    c.path(f"M {out_x:.1f} {y_main:.1f} L {out_x:.1f} {bend:.1f} L {rx0 + rw / 2:.1f} {bend:.1f} "
           f"L {rx0 + rw / 2:.1f} {y_top + top_h:.1f}")

    # 下方：诊断与修复回路
    dx = xs[2]
    c.box(dx, y_diag, CANVAS_W - MARGIN - dx, diag_h, [
        T("诊断"),
        B("解析、规范形与严格编译 → 表与列的存在性及归属 → GROUP BY 覆盖 → 试执行"),
    ], name="H 诊断")
    c.arrow(cx[5], y_main + main_h, cx[5], y_diag)
    dy = y_diag + diag_h / 2
    c.path(f"M {dx:.1f} {dy:.1f} L {cx[1]:.1f} {dy:.1f} L {cx[1]:.1f} {y_main + main_h:.1f}", dash=DASH)
    c.block([B("未通过诊断时，"), B("附失败原因重新生成"), B("（至多两轮）")],
            MARGIN, y_diag - 18, cx[1] - MARGIN - 20, diag_h + 18, where="回路说明")
    c.save()


# ---------------------------------------------------------------- 图 2：同一查询的四种表示

def figure2() -> None:
    title = 44                                   # 面板标题占用的高度
    y1, h1 = MARGIN + title, 7 * LH + 26
    y2, h2 = y1 + h1 + 64 + title, 22 + 56 + 48 + 4 * LH + 30 + 22
    y3, h3 = y2 + h2 + 64 + title, 5 * LH + 26
    c = Canvas(CANVAS_W, int(y3 + h3 + MARGIN), "fig2_ir_example")
    left, right = MARGIN, CANVAS_W - MARGIN

    # (a) 自然语言与模式：示例取自 BIRD 开发集第 46 题（california_schools）
    aw = 850
    c.panel(left, y1, aw, h1, "(a) 自然语言问题与数据库模式")
    c.block([
        T("问题：1～12 年级在读人数最多的州立特殊学校是哪所？"),
        B("外部知识：州立特殊学校指 DOC = 31"),
        B("相关模式："),
        B("    schools (CDSCode, School, DOC, …)"),
        B("    frpm (CDSCode, Enrollment (K-12), …)"),
        B("    外键：frpm.CDSCode → schools.CDSCode"),
    ], left + 24, y1 + 13, aw - 48, h1 - 26, align="left", where="(a)")

    # (b) 标注 SQL
    bx = left + aw + 60
    bw = right - bx
    c.panel(bx, y1, bw, h1, "(b) 标注 SQL（SQLite）")
    c.block([
        B("SELECT T2.School"),
        B("FROM frpm AS T1"),
        B("INNER JOIN schools AS T2"),
        B("    ON T1.CDSCode = T2.CDSCode"),
        B("WHERE T2.DOC = 31"),
        B("ORDER BY T1.`Enrollment (K-12)` DESC"),
        B("LIMIT 1"),
    ], bx + 24, y1 + 13, bw - 48, h1 - 26, align="left", where="(b)")

    # (c) JSON-IR 树：节点与 sql_to_ir.py 对该查询的实际输出一一对应
    c.panel(left, y2, right - left, h2, "(c) JSON-IR（以树形展示）")
    inner_l, inner_r = left + 24, right - 24
    root_w, root_h, ry = 260, 56, y2 + 22
    rc = (left + right) / 2
    c.box(rc - root_w / 2, ry, root_w, root_h, [T("query")], style="key", pad_y=4)
    kids = [
        (330, [T("select"), B("column: schools.School")]),
        (530, [T("from: join (inner)"), B("left: frpm AS T1"), B("right: schools AS T2"),
               B("on: frpm.CDSCode = schools.CDSCode")]),
        (330, [T("where: compare (=)"), B("column: schools.DOC"), B("literal: 31")]),
        (440, [T("order_by, limit"), B("column: frpm.Enrollment (K-12)"), B("dir: desc"), B("limit: 1")]),
    ]
    kgap = (inner_r - inner_l - sum(w for w, _ in kids)) / 3
    bus, ky = ry + root_h + 24, ry + root_h + 48
    kh = y2 + h2 - 22 - ky
    x, centers = inner_l, []
    for w, lines in kids:
        c.box(x, ky, w, kh, [])
        c.block(lines, x + 18, ky + 15, w - 36, len(lines) * LH, align="left", where="(c) 节点")   # 顶端对齐
        centers.append(x + w / 2)
        x += w + kgap
    c.path(f"M {rc:.1f} {ry + root_h:.1f} L {rc:.1f} {bus:.1f}", arrow=False)
    c.path(f"M {centers[0]:.1f} {bus:.1f} L {centers[-1]:.1f} {bus:.1f}", arrow=False)
    for x in centers:
        c.path(f"M {x:.1f} {bus:.1f} L {x:.1f} {ky:.1f}", arrow=False)

    # (a) → (c) 模型生成；(b) → (c) 转换器；标注位于面板标题右侧的空白处
    for x, text in ((left + aw * 0.72, "模型生成"), (bx + bw * 0.5, "转换器（构造训练目标）")):
        c.arrow(x, y1 + h1, x, y2)
        c.label(x + 14, y1 + h1 + 46, B(text))

    # (d) 编译结果：compiler.py 对该 IR 的实际输出（SQL Server，换行也与输出一致），灰底为方言改写
    c.panel(left, y3, right - left, h3, "(d) 编译到 SQL Server 的结果")
    sql = ["SELECT T2.School",
           "FROM frpm AS T1 INNER JOIN schools AS T2 ON T1.CDSCode = T2.CDSCode",
           "WHERE T2.DOC = 31",
           "ORDER BY T1.[Enrollment (K-12)] DESC",
           "OFFSET 0 ROWS FETCH NEXT 1 ROWS ONLY"]
    marks = {3: "[Enrollment (K-12)]", 4: sql[4]}
    tx, ty = left + 24, y3 + (h3 - len(sql) * LH) / 2
    for i, text in enumerate(sql):
        base = ty + (i + 1) * LH - 0.30 * LH
        if i in marks:
            pre = text[:text.index(marks[i])]
            c.rect(tx + measure(pre, FS) - 4, base - FS * 0.88, measure(marks[i], FS) + 8, FS * 1.18,
                   fill=GRAY_LIGHT, stroke=GRAY_LIGHT, sw=0, rx=0)
        c.text(tx, base, text, FS)
    c.block([
        B("灰底为编译器按目标方言改写之处："),
        B("含空格的标识符改用方括号，"),
        B("LIMIT 改写为 OFFSET…FETCH。"),
    ], 1230, y3 + 13, right - 24 - 1230, h3 - 26, align="left", where="(d) 注")
    x = (left + right) / 2
    c.arrow(x, y2 + h2, x, y3)
    c.label(x + 14, y2 + h2 + 46, B("编译器"))
    c.save()


# ---------------------------------------------------------------- 图 5：治理策略的可执行判据

def figure5() -> None:
    left, right = MARGIN, CANVAS_W - MARGIN
    y_a = MARGIN + 44
    bh, vgap, vh, hb = 148, 36, 106, 148
    yv = y_a + 2 * bh + vgap + 60
    yn = yv + vh + 42
    yb = yn + 80
    c = Canvas(CANVAS_W, int(yb + hb + MARGIN), "fig5_governance_oracle")

    # (a) 改写型策略：参考路径与被测路径
    c.label(left + 2, y_a - 13, T("(a) 改写型策略（行级过滤、列脱敏）"))
    y1, y2 = y_a, y_a + bh + vgap
    c.box(left, y1 + (2 * bh + vgap - 150) / 2, 236, 150, [T("原查询 $Q$"), T("原数据库 $D$"), T("访问策略 $P$")],
          name="输入")
    x1, w1, x2, w2 = 330, 560, 962, 380
    c.box(x1, y1, w1, bh, [
        T("参考路径：构造受限数据库 $D_P$"), B("以同名临时视图遮蔽原表，"), B("把策略 $P$ 写入视图定义"),
    ], name="R1")
    c.box(x2, y1, w2, bh, [T("执行原查询"), B("$R$ = Exec($Q$, $D_P$)")], name="R2")
    c.box(x1, y2, w1, bh, [
        T("被测路径：按策略 $P$ 改写查询"), B("R0 恒等；R1 正则；R1S 保守正则；"), B("R2 语法树；R3 IR 变换"),
    ], name="T1")
    c.box(x2, y2, w2, bh, [T("执行改写后的查询 $Q$′"), B("$G$ = Exec($Q$′, $D$)")], name="T2")
    m1, m2 = y1 + bh / 2, y2 + bh / 2
    fork = (left + 236 + x1) / 2
    cy = (m1 + m2) / 2
    c.path(f"M {left + 236} {cy:.1f} L {fork:.1f} {cy:.1f} L {fork:.1f} {m1:.1f} L {x1} {m1:.1f}")
    c.path(f"M {fork:.1f} {cy:.1f} L {fork:.1f} {m2:.1f} L {x1} {m2:.1f}")
    c.arrow(x1 + w1, m1, x2, m1)
    c.arrow(x1 + w1, m2, x2, m2)

    # 判定：比较 G 与 R 两个多重集
    xj, wj = 1436, right - 1436
    c.box(xj, y1, wj, 2 * bh + vgap, [T("比较多重集"), T("$G$ 与 $R$")], name="判定")
    c.arrow(x2 + w2, m1, xj, m1)
    c.arrow(x2 + w2, m2, xj, m2)

    # 三种结论
    vg = 34
    vw = (right - left - 2 * vg) / 3
    outcomes = [([B("$G − R ≠$ ∅"), T("泄漏：返回了策略不允许的行")], "fail"),
                ([B("$G − R =$ ∅ 且 $R − G ≠$ ∅"), T("过度限制：缺少应当返回的行")], "plain"),
                ([B("$G = R$"), T("正确")], "plain")]
    bus = y2 + bh + 30
    xc = xj + wj / 2
    centers = [left + k * (vw + vg) + vw / 2 for k in range(3)]
    c.path(f"M {xc:.1f} {y2 + bh:.1f} L {xc:.1f} {bus:.1f} L {centers[0]:.1f} {bus:.1f} L {centers[0]:.1f} {yv:.1f}")
    for x in centers[1:]:
        c.arrow(x, bus, x, yv)
    for k, (lines, style) in enumerate(outcomes):
        c.box(left + k * (vw + vg), yv, vw, vh, lines, style=style, name=f"结论{k}")
    c.label(left + 2, yn, B("有效样本对：仅统计施加策略后结果发生变化的样本对，即 $R ≠$ Exec($Q$, $D$)。"),
            limit=right - left)

    # (b) 拒绝型策略
    c.label(left + 2, yb - 13, T("(b) 拒绝型策略（表白名单、列黑名单）"))
    c.box(left, yb, 430, hb, [T("构造空模式副本"), B("只保留表结构，"), B("并删去被禁的表与列")], name="B1")
    c.box(506, yb, 470, hb, [T("在副本上预编译 $Q$"), B("由 SQLite 解析名字，"), B("不执行，不读取数据")], name="B2")
    xb = 1066
    hh = (hb - 18) / 2
    c.box(xb, yb, right - xb, hh, [B("报错：引用了被禁对象，应当拒绝")], name="B3", pad_y=4)
    c.box(xb, yb + hh + 18, right - xb, hh, [B("通过：未引用被禁对象，应当放行")], name="B4", pad_y=4)
    m = yb + hb / 2
    c.arrow(left + 430, m, 506, m)
    f2 = (976 + xb) / 2
    c.path(f"M 976 {m:.1f} L {f2:.1f} {m:.1f} L {f2:.1f} {yb + hh / 2:.1f} L {xb} {yb + hh / 2:.1f}")
    c.path(f"M {f2:.1f} {m:.1f} L {f2:.1f} {yb + hb - hh / 2:.1f} L {xb} {yb + hb - hh / 2:.1f}")
    c.save()


def main() -> None:
    print("生成示意图：")
    figure1()
    figure2()
    figure5()


if __name__ == "__main__":
    main()
