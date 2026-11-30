"""
IR 规范形检查器 (ir_lint.py)
==============================

为什么需要它
------------
覆盖率评测回答的是"IR 能不能表达 SQL"，答案已经是 100%。
但 IR 还要当**生成目标**用，这引出一个覆盖率指标结构上看不见的问题:

    同一个语义，IR 允许多种合法编码。

编译器宽松地照单全收（对编译器是优点），但对生成模型是硬伤:
  1. 概率质量被切分到多个等价编码上，学习效率下降
  2. 约束解码的语法允许多条路径，无法把非法空间压到最小
  3. 结构化评测（IR 树编辑距离 / 子句级 F1）会把"换个写法"误判成错误

sql_to_ir.py 产出的 gold IR 恰好总是规范形，所以这个问题在覆盖率上不可见。
但模型不会自动遵守一个没写下来的约定。

本脚本把规范形显式化，用于三处:
  (a) 断言 gold IR 全部是规范形（生成训练数据前必跑）
  (b) 校验模型输出（推理时，非规范形 → 先归一化再比较）
  (c) 生成约束解码语法时，确保语法只允许规范形

用法:
  python ir_lint.py cov_bird_dev.json cov_spider_dev.json
  python ir_lint.py cov_*.json --fix-report noncanonical.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- 闭集词表
# 与 audit_ir.py --emit-schema 的产物保持一致；这里写死是为了让 lint 可独立运行
EXPR_TAGS = {"column", "star", "literal", "keyword", "func", "window", "binop",
             "neg", "case", "cast", "subquery", "cond", "raw"}
COND_TAGS = {"compare", "and", "or", "not", "in", "exists", "between",
             "is_null", "truthy", "raw"}
SOURCE_TAGS = {"table", "subquery", "join", "raw"}
JOIN_TYPES = {"inner", "left", "right", "full", "cross"}
SET_OPS = {"union", "union_all", "intersect", "except"}
DIRS = {"asc", "desc"}
NULLS = {"first", "last"}
FRAME_KINDS = {"ROWS", "RANGE", "GROUPS"}


class Issue:
    __slots__ = ("path", "rule", "detail")

    def __init__(self, path, rule, detail=""):
        self.path, self.rule, self.detail = path, rule, detail

    def __repr__(self):
        return f"{self.rule} @ {self.path}" + (f"  {self.detail}" if self.detail else "")


# ---------------------------------------------------------------- 规范形规则
def lint_expr(e, path, out, allow_raw):
    if not isinstance(e, dict):
        # [C1] 裸标量简写：编译器接受 args:[..., 2]，规范形要求 {"expr":"literal","value":2}
        out.append(Issue(path, "C1-裸标量简写", repr(e)[:40]))
        return
    tag = e.get("expr")
    if tag not in EXPR_TAGS:
        out.append(Issue(path, "V1-未知expr标签", str(tag)))
        return
    if tag == "raw" and not allow_raw:
        out.append(Issue(path, "V0-raw逃生舱", (e.get("sql") or "")[:60]))
        return

    if tag == "column":
        if not e.get("name"):
            out.append(Issue(path, "V2-column缺name"))
        # [C15] occ 只在自连接时出现，且必须是非负整数。
        # occ=0 是默认值，显式写出属冗余。
        occ = e.get("occ")
        if occ is not None:
            if not isinstance(occ, int) or occ < 0:
                out.append(Issue(path, "V1-occ非法", repr(occ)))
            elif occ == 0:
                out.append(Issue(path, "C15-冗余occ(0为默认)"))
            elif not e.get("table"):
                out.append(Issue(path, "C16-occ必须与table同时出现"))
        # [C2] "*" 有两种编码：{"expr":"star"} 与 column(name="*")，规范形只允许前者
        if e.get("name") == "*":
            out.append(Issue(path, "C2-star应用star标签"))
    elif tag == "literal":
        if "value" not in e:
            out.append(Issue(path, "V2-literal缺value"))
        # [C3] dtype 字段编译器从不使用，属死字段，规范形应删除
        if "dtype" in e:
            out.append(Issue(path, "C3-死字段dtype"))
    elif tag == "func":
        if not e.get("name"):
            out.append(Issue(path, "V2-func缺name"))
        for i, a in enumerate(e.get("args", [])):
            lint_expr(a, f"{path}.args[{i}]", out, allow_raw)
    elif tag == "binop":
        lint_expr(e.get("left"), path + ".left", out, allow_raw)
        lint_expr(e.get("right"), path + ".right", out, allow_raw)
    elif tag == "neg":
        lint_expr(e.get("operand"), path + ".operand", out, allow_raw)
    elif tag == "cast":
        lint_expr(e.get("operand"), path + ".operand", out, allow_raw)
    elif tag == "keyword":
        if not e.get("name"):
            out.append(Issue(path, "V2-keyword缺name"))
    elif tag == "case":
        # [C13] 规范形只允许 searched CASE。简单 CASE (CASE x WHEN v ...) 必须
        #       在转换阶段展开为 CASE WHEN x = v，否则 IR 出现同义多形。
        for k in ("operand", "this"):
            if e.get(k) is not None:
                out.append(Issue(path, "C13-简单CASE未展开", k))
        if not e.get("cases"):
            out.append(Issue(path, "V2-case缺cases"))
        for i, c in enumerate(e.get("cases", [])):
            lint_cond(c.get("when"), f"{path}.cases[{i}].when", out, allow_raw)
            lint_expr(c.get("then"), f"{path}.cases[{i}].then", out, allow_raw)
        if e.get("else") is not None:
            lint_expr(e["else"], path + ".else", out, allow_raw)
    elif tag == "window":
        lint_expr(e.get("func"), path + ".func", out, allow_raw)
        for i, p in enumerate(e.get("partition_by", []) or []):
            lint_expr(p, f"{path}.partition_by[{i}]", out, allow_raw)
        for i, o in enumerate(e.get("order_by", []) or []):
            lint_ordered(o, f"{path}.order_by[{i}]", out, allow_raw)
        fr = e.get("frame")
        if isinstance(fr, str):
            # [C4] frame 用 SQL 文本 = 隐藏 raw
            out.append(Issue(path + ".frame", "C4-frame文本透传", fr[:50]))
        elif isinstance(fr, dict) and fr.get("kind") not in FRAME_KINDS:
            out.append(Issue(path + ".frame", "V1-未知frame.kind", str(fr.get("kind"))))
    elif tag == "subquery":
        lint_query(e.get("query"), path + ".query", out, allow_raw)
    elif tag == "cond":
        # [C5] expr:"cond" 与 cond:"truthy" 互逆，可无限套娃。
        #      规范形: 条件出现在条件位时直接写 cond，不经 expr 包装。
        inner = e.get("cond") or {}
        if isinstance(inner, dict) and inner.get("cond") == "truthy":
            out.append(Issue(path, "C5-互逆包装cond/truthy"))
        lint_cond(inner, path + ".cond", out, allow_raw)


def lint_cond(c, path, out, allow_raw):
    if not isinstance(c, dict):
        out.append(Issue(path, "V2-cond非对象", repr(c)[:40]))
        return
    tag = c.get("cond")
    if tag not in COND_TAGS:
        out.append(Issue(path, "V1-未知cond标签", str(tag)))
        return
    if tag == "raw" and not allow_raw:
        out.append(Issue(path, "V0-raw逃生舱", (c.get("sql") or "")[:60]))
        return

    if tag == "compare":
        lint_expr(c.get("left"), path + ".left", out, allow_raw)
        lint_expr(c.get("right"), path + ".right", out, allow_raw)
    elif tag in ("and", "or"):
        ops = c.get("operands") or []
        if len(ops) < 2:
            out.append(Issue(path, "C6-and/or操作数少于2"))
        # [C7] 同类嵌套未拍平：and(and(a,b),c) 应为 and(a,b,c)
        for i, o in enumerate(ops):
            if isinstance(o, dict) and o.get("cond") == tag:
                out.append(Issue(f"{path}.operands[{i}]", "C7-同类布尔未拍平"))
            lint_cond(o, f"{path}.operands[{i}]", out, allow_raw)
    elif tag == "not":
        inner = c.get("operand") or {}
        # [C8] not(in/exists/is_null) 应改用各自的 negated 标志
        if isinstance(inner, dict) and inner.get("cond") in ("in", "exists", "is_null"):
            out.append(Issue(path, "C8-应用negated而非not包装",
                             str(inner.get("cond"))))
        lint_cond(inner, path + ".operand", out, allow_raw)
    elif tag == "in":
        lint_expr(c.get("expr"), path + ".expr", out, allow_raw)
        if ("subquery" in c) == ("values" in c):
            out.append(Issue(path, "V2-in需且仅需subquery或values之一"))
        if "subquery" in c:
            lint_query(c["subquery"], path + ".subquery", out, allow_raw)
        for i, v in enumerate(c.get("values", []) or []):
            lint_expr(v, f"{path}.values[{i}]", out, allow_raw)
    elif tag == "exists":
        lint_query(c.get("subquery"), path + ".subquery", out, allow_raw)
    elif tag == "between":
        for k in ("expr", "low", "high"):
            lint_expr(c.get(k), f"{path}.{k}", out, allow_raw)
    elif tag == "is_null":
        lint_expr(c.get("expr"), path + ".expr", out, allow_raw)
    elif tag == "truthy":
        inner = c.get("expr")
        if isinstance(inner, dict) and inner.get("expr") == "cond":
            out.append(Issue(path, "C5-互逆包装cond/truthy"))
        lint_expr(inner, path + ".expr", out, allow_raw)


def lint_ordered(o, path, out, allow_raw):
    if not isinstance(o, dict):
        out.append(Issue(path, "V2-order项非对象"))
        return
    lint_expr(o.get("expr"), path + ".expr", out, allow_raw)
    if str(o.get("dir", "asc")).lower() not in DIRS:
        out.append(Issue(path, "V1-未知排序方向", str(o.get("dir"))))
    if "nulls" in o and str(o["nulls"]).lower() not in NULLS:
        out.append(Issue(path, "V1-未知nulls取值", str(o["nulls"])))
    # [C9] 显式写出与方言默认相同的 nulls 属冗余
    if "nulls" in o:
        default = "first" if str(o.get("dir", "asc")).lower() == "asc" else "last"
        if str(o["nulls"]).lower() == default:
            out.append(Issue(path, "C9-冗余nulls(等于默认)"))


def lint_source(s, path, out, allow_raw):
    if not isinstance(s, dict):
        out.append(Issue(path, "V2-source非对象"))
        return
    tag = s.get("source")
    if tag not in SOURCE_TAGS:
        out.append(Issue(path, "V1-未知source标签", str(tag)))
        return
    if tag == "raw" and not allow_raw:
        out.append(Issue(path, "V0-raw逃生舱", (s.get("sql") or "")[:60]))
        return
    if tag == "table" and not s.get("name"):
        out.append(Issue(path, "V2-table缺name"))
    if tag == "subquery":
        lint_query(s.get("query"), path + ".query", out, allow_raw)
    if tag == "join":
        jt = str(s.get("join_type", "inner")).lower()
        if jt not in JOIN_TYPES:
            out.append(Issue(path, "V1-未知join_type", jt))
        if jt == "cross" and (s.get("on") or s.get("using")):
            out.append(Issue(path, "V2-cross join不应有on/using"))
        if jt != "cross" and not s.get("on") and not s.get("using"):
            out.append(Issue(path, "V2-join缺on和using"))
        # [C14] on 与 using 互斥
        if s.get("on") and s.get("using"):
            out.append(Issue(path, "C14-on与using并存"))
        lint_source(s.get("left"), path + ".left", out, allow_raw)
        lint_source(s.get("right"), path + ".right", out, allow_raw)
        if s.get("on"):
            lint_cond(s["on"], path + ".on", out, allow_raw)


def lint_query(q, path, out, allow_raw):
    if not isinstance(q, dict):
        out.append(Issue(path, "V2-query非对象"))
        return
    if q.get("set_op"):
        so = q["set_op"]
        if so.get("op") not in SET_OPS:
            out.append(Issue(path, "V1-未知set_op", str(so.get("op"))))
        ops = so.get("operands") or []
        if len(ops) < 2:
            out.append(Issue(path, "V2-set_op操作数少于2"))
        for i, sub in enumerate(ops):
            # [C7] 同类同distinct的集合运算应拍平
            if isinstance(sub, dict) and isinstance(sub.get("set_op"), dict) \
                    and sub["set_op"].get("op") == so.get("op"):
                out.append(Issue(f"{path}.set_op.operands[{i}]", "C7-同类集合运算未拍平"))
            lint_query(sub, f"{path}.set_op.operands[{i}]", out, allow_raw)
    else:
        sel = q.get("select")
        if not sel:
            out.append(Issue(path, "V2-query缺select"))
        for i, it in enumerate(sel or []):
            # [C10] select 项必须是 {"expr": <expr节点>}，不能是裸 expr 节点
            if not (isinstance(it, dict) and isinstance(it.get("expr"), dict)):
                out.append(Issue(f"{path}.select[{i}]", "C10-select项非{expr:...}形式"))
                lint_expr(it, f"{path}.select[{i}]", out, allow_raw)
            else:
                lint_expr(it["expr"], f"{path}.select[{i}].expr", out, allow_raw)
        if q.get("from"):
            lint_source(q["from"], path + ".from", out, allow_raw)
        if q.get("where"):
            lint_cond(q["where"], path + ".where", out, allow_raw)
        for i, g in enumerate(q.get("group_by", []) or []):
            lint_expr(g, f"{path}.group_by[{i}]", out, allow_raw)
        if q.get("having"):
            lint_cond(q["having"], path + ".having", out, allow_raw)
            if not q.get("group_by"):
                out.append(Issue(path, "C11-having无group_by"))
    for i, o in enumerate(q.get("order_by", []) or []):
        lint_ordered(o, f"{path}.order_by[{i}]", out, allow_raw)
    if q.get("offset") is not None and q.get("limit") is None:
        out.append(Issue(path, "C12-offset无limit(方言可移植性风险)"))
    for i, cte in enumerate(q.get("with", []) or []):
        lint_query(cte.get("query"), f"{path}.with[{i}].query", out, allow_raw)


def lint_ir(ir, allow_raw=False):
    out = []
    lint_query(ir, "$", out, allow_raw)
    return out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="coverage_report.json (含 ir 字段)")
    ap.add_argument("--allow-raw", action="store_true",
                    help="不把 raw 节点算作问题(默认算)")
    ap.add_argument("--fix-report", help="把有问题的样本导出到此文件")
    ap.add_argument("--show", type=int, default=10, help="每类问题展示几条样本")
    args = ap.parse_args()

    total, bad = 0, 0
    rules = Counter()
    examples = {}
    bad_records = []

    for f in args.files:
        for rec in json.loads(Path(f).read_text(encoding="utf-8")):
            ir = rec.get("ir")
            if not ir:
                continue
            total += 1
            issues = lint_ir(ir, allow_raw=args.allow_raw)
            if issues:
                bad += 1
                bad_records.append({"file": f, "id": rec.get("id"),
                                    "db_id": rec.get("db_id"),
                                    "sql": (rec.get("sql") or "")[:200],
                                    "issues": [repr(i) for i in issues[:20]]})
            for i in issues:
                rules[i.rule] += 1
                examples.setdefault(i.rule, []).append(
                    (rec.get("id"), rec.get("db_id"), i.path, i.detail,
                     (rec.get("sql") or "")[:110]))

    bar = "=" * 72
    print(f"\n{bar}\nIR 规范形检查  (共 {total} 条)\n{bar}")
    print("闭集词表规模(静态声明): "
          f"expr={len(EXPR_TAGS)-1} cond={len(COND_TAGS)-1} source={len(SOURCE_TAGS)-1} "
          f"join={len(JOIN_TYPES)} set_op={len(SET_OPS)} dir={len(DIRS)} nulls={len(NULLS)} "
          f"frame={len(FRAME_KINDS)}   (不含 raw)")
    print(f"规范形通过 : {total-bad}/{total} "
          f"({(total-bad)/max(total,1)*100:.2f}%)")
    print(f"存在问题   : {bad}")
    if not rules:
        print("\n✓ 全部 IR 均为规范形。可直接作为约束解码语法与结构化评测的基准。")
        return
    print("\n问题分布 (V=合法性, C=规范形):")
    for rule, n in rules.most_common():
        print(f"  {rule:<32} x{n}")
        for ex in examples[rule][:args.show]:
            print(f"      id={ex[0]} db={ex[1]} {ex[2]} {ex[3]}")
            print(f"        {ex[4]}")
    if args.fix_report:
        Path(args.fix_report).write_text(
            json.dumps(bad_records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n问题样本已导出: {args.fix_report}")


if __name__ == "__main__":
    main()
