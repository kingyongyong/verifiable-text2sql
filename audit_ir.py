"""
IR 审计脚本 —— 直接吃 coverage_report.json，不用重跑评测
============================================================

回答论文里必须回答的四个问题:

  1. IR 到底是不是闭集?       → 遍历所有 IR 树，统计每个枚举位的实际取值集合。
                                 func.name 那一行的数字决定能否宣称"闭集"、
                                 能否用 JSON-Schema enum 做约束解码。
  2. raw 真的是 0 吗?          → 不信 raw_events，直接在 IR 树里找 raw 节点。
                                 两个数字对不上 = 存在未记账的隐藏 raw 通道。
  3. 执行等价里有多少是弱测试? → gold 返回 0 行/1 行的样本，"通过"几乎无信息量。
  4. 强弱指标是否互相印证?     → 交叉表: 执行等价通过但 AST 不一致的样本，
                                 就是需要人工确认的"等价改写"。

用法:
  python audit_ir.py coverage_report.json
  python audit_ir.py cov_bird_train.json cov_spider_train.json --out ir_vocab.json
  python audit_ir.py cov_*.json --emit-schema ir_schema.json
"""
import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# IR 里所有"应该是闭集"的槽位。key = 槽位名, value = 取值提取函数
OPEN_SLOTS = {
    "expr.tag": lambda n: n.get("expr") if isinstance(n.get("expr"), str) else None,
    "cond.tag": lambda n: n.get("cond") if isinstance(n.get("cond"), str) else None,
    "source.tag": lambda n: n.get("source") if isinstance(n.get("source"), str) else None,
    "func.name": lambda n: n.get("name") if n.get("expr") == "func" else None,
    "binop.op": lambda n: n.get("op") if n.get("expr") == "binop" else None,
    "compare.op": lambda n: n.get("op") if n.get("cond") == "compare" else None,
    "cast.to": lambda n: n.get("to") if n.get("expr") == "cast" else None,
    "set_op.op": lambda n: (n.get("set_op") or {}).get("op")
    if isinstance(n.get("set_op"), dict) else None,
    "join.type": lambda n: n.get("join_type") if n.get("source") == "join" else None,
    "order.dir": lambda n: n.get("dir") if "dir" in n else None,
    "order.nulls": lambda n: n.get("nulls") if "nulls" in n else None,
    "frame.kind": lambda n: (n.get("frame") or {}).get("kind")
    if isinstance(n.get("frame"), dict) else None,
    "frame.raw": lambda n: n.get("frame") if isinstance(n.get("frame"), str) else None,
}


def walk(node, path="$"):
    """深度优先遍历 IR，yield (path, dict节点)"""
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from walk(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}[{i}]")


def is_raw(n):
    """IR 树里真实存在的 raw 节点（三层逃生舱都查）"""
    for layer in ("expr", "cond", "source"):
        if n.get(layer) == "raw":
            return layer
    return None


def audit(records, name=""):
    vocab = defaultdict(Counter)
    raw_hits, raw_declared = [], Counter()
    notes = defaultdict(Counter)
    node_count = []
    rows_stat = Counter()
    cross = Counter()
    exec_total = 0

    for rec in records:
        ir = rec.get("ir")
        if ir:
            nodes = list(walk(ir))
            node_count.append(len(nodes))
            for path, n in nodes:
                for slot, fn in OPEN_SLOTS.items():
                    try:
                        v = fn(n)
                    except Exception:
                        v = None
                    if isinstance(v, str) and v:
                        vocab[slot][v] += 1
                layer = is_raw(n)
                if layer:
                    raw_hits.append({"id": rec.get("id"), "db": rec.get("db_id"),
                                     "layer": layer, "path": path,
                                     "sql": (n.get("sql") or "")[:60]})
        for ev in rec.get("raw_events", []):
            raw_declared[ev.get("kind", "?")] += 1
        for nt in rec.get("notes", []):
            notes[nt.get("kind", "?")][nt.get("detail", "?")] += 1

        # 执行强度: 优先用 rows 字段, 退回解析 exec_note
        rows = rec.get("rows")
        if rows is None:
            m = re.match(r"rows=(\d+)/", rec.get("exec_note", "") or "")
            rows = int(m.group(1)) if m else None
        if rows is not None:
            exec_total += 1
            rows_stat["0行 空结果(零信息)" if rows == 0 else
            "1行 标量/topn(弱)" if rows == 1 else
            "2-5行(偏弱)" if rows <= 5 else ">5行(强)"] += 1

        # 强弱指标交叉核对
        em, am = rec.get("exec_match"), rec.get("ast_match")
        if em is not None and am is not None:
            cross[(bool(em), bool(am))] += 1

    bar = "=" * 72
    print(f"\n{bar}\n审计: {name}  (样本 {len(records)})\n{bar}")

    print("\n[1] IR 枚举位规模 —— 决定能否宣称闭集 / 能否做约束解码")
    print(f"    {'槽位':<14}{'取值数':>7}{'出现次数':>10}   实际取值")
    for slot in OPEN_SLOTS:
        c = vocab[slot]
        if not c:
            continue
        vals = [v for v, _ in c.most_common(14)]
        more = f" …+{len(c) - 14}" if len(c) > 14 else ""
        warn = "  ⚠疑似开集" if slot in ("func.name", "cast.to") and len(c) > 80 else ""
        print(f"    {slot:<14}{len(c):>7}{sum(c.values()):>10}   "
              f"{', '.join(vals)}{more}{warn}")
    if vocab["frame.raw"]:
        print("    ⚠ frame.raw 非空 = window frame 仍以 SQL 文本透传（隐藏 raw）")

    print("\n[2] raw 逃生舱实查 —— 不信 raw_events，直接查树")
    print(f"    raw_events 声明数 : {sum(raw_declared.values())}")
    print(f"    IR 树中实际 raw   : {len(raw_hits)}")
    if len(raw_hits) != sum(raw_declared.values()):
        print("    ⚠⚠ 两者不一致 = 存在未被记账的隐藏 raw 通道，覆盖率统计不可信")
    for h in raw_hits[:15]:
        print(f"      id={h['id']} db={h['db']} [{h['layer']}] {h['path']}  {h['sql']}")
    if len(raw_hits) > 15:
        print(f"      … 另有 {len(raw_hits) - 15} 条")
    if raw_declared:
        print("    raw_events 分类 (= IR 待扩展点):")
        for k, v in raw_declared.most_common(12):
            print(f"      {k:<40} x{v}")

    if notes:
        print("\n[3] 开集观测 (notes) —— 闭集论证的直接材料")
        for kind, c in notes.items():
            print(f"    {kind}: {len(c)} 种, 共 {sum(c.values())} 次")
            for v, n in c.most_common(25):
                print(f"      {v:<24} x{n}")

    print("\n[4] 执行等价的测试强度 —— 有多少'通过'其实没测出东西")
    if exec_total:
        for k in ["0行 空结果(零信息)", "1行 标量/topn(弱)", "2-5行(偏弱)", ">5行(强)"]:
            v = rows_stat.get(k, 0)
            print(f"    {k:<22}{v:>7}  ({v / exec_total * 100:5.2f}%)")
        weak = rows_stat.get("0行 空结果(零信息)", 0) + rows_stat.get("1行 标量/topn(弱)", 0)
        print(f"    → 弱测试(0行+1行)合计 : {weak}/{exec_total} = {weak / exec_total * 100:.2f}%")
    else:
        print("    (无行数记录，可能未开启执行等价)")

    if cross:
        print("\n[5] 强弱指标交叉核对")
        meaning = {(True, True): "完全一致，无需人工看",
                   (True, False): "等价改写 —— 必须逐条确认是保语义的",
                   (False, True): "异常：AST 相同却执行不同，检查评测环境",
                   (False, False): "真错误"}
        print(f"    {'执行等价':<10}{'AST一致':<10}{'样本数':>8}   含义")
        for k in [(True, True), (True, False), (False, True), (False, False)]:
            if cross.get(k):
                print(f"    {str(k[0]):<10}{str(k[1]):<10}{cross[k]:>8}   {meaning[k]}")

    if node_count:
        node_count.sort()
        n = len(node_count)
        print(f"\n[6] IR 规模: 节点数 中位数={node_count[n // 2]} "
              f"p90={node_count[int(n * 0.9)]} max={node_count[-1]}")
    return {k: dict(v) for k, v in vocab.items()}


def emit_schema(vocab, path):
    """把实测词表固化成 JSON-Schema 片段，可直接编译成 GBNF 做约束解码。"""
    schema = {
        "$comment": "由 audit_ir.py 从实测语料自动生成；enum 即为 IR 的闭集词表",
        "definitions": {
            slot.replace(".", "_"): {"enum": sorted(vals)}
            for slot, vals in vocab.items() if vals and slot != "frame.raw"
        },
    }
    Path(path).write_text(json.dumps(schema, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"JSON-Schema 片段已导出: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="coverage_report.json (可多个)")
    ap.add_argument("--out", default="ir_vocab.json", help="导出合并后的词表")
    ap.add_argument("--emit-schema", help="同时导出 JSON-Schema enum 片段")
    args = ap.parse_args()

    # 展开 shell 通配符 (Windows 下 shell 不自动展开)
    expanded = []
    for pat in args.files:
        matches = glob.glob(pat)
        expanded.extend(matches if matches else [pat])

    merged = defaultdict(Counter)
    for f in expanded:
        recs = json.loads(Path(f).read_text(encoding="utf-8"))
        for slot, c in audit(recs, name=Path(f).name).items():
            merged[slot].update(c)

    if len(expanded) > 1:
        print("\n" + "=" * 72 + "\n合并词表 (全部数据集)\n" + "=" * 72)
        for slot, c in merged.items():
            if c:
                print(f"    {slot:<14}{len(c):>7} 种   {', '.join(sorted(c)[:14])}"
                      f"{' …' if len(c) > 14 else ''}")

    out = {k: dict(v) for k, v in merged.items()}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"\n词表已导出: {args.out}")
    if args.emit_schema:
        emit_schema(out, args.emit_schema)


if __name__ == "__main__":
    main()
