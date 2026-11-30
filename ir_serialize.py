"""
IR 序列化 (ir_serialize.py)
=============================

**为什么单独抽一个模块**

IR 比 SQL 长 5 倍，这是本方案最大的风险(风险登记册 R1):输出越长，
小模型出错机会越多、越慢、越贵。而"内网部署、算力有限"正是论文动机。

好消息是:IR 的长度大部分是**结构性冗余**(键名、括号、嵌套)，
不是决策信息。压缩它语义零损失，是纯赚的。

三档方案(语义完全等价，可双向转换):

  verbose  {"expr": "column", "name": "x", "table": "t"}      基线
  compact  {"expr":"column","name":"x","table":"t"}           去空格
  short    {"e":"c","n":"x","t":"t"}                          短键+短值

Struct-SQL 承认其中间表示带来 3.6x token 开销并影响延迟与成本，
并在 future work 里建议探索更简洁的模板。本模块正是回应这一点。

**关键约束**:序列化格式是受控变量。C/D/F 组必须用同一档，
换档必须重新训练，不能只换推理。

用法:
  from ir_serialize import dumps, loads, MODES
  s = dumps(ir, mode="short")
  ir2 = loads(s, mode="short")     # 保证 ir2 == ir

  # 实测三档开销
  python ir_serialize.py --cov cov_bird_train.json
"""
import json

MODES = ("verbose", "compact", "short")

# ---------------------------------------------------------------- 短键映射
# 设计原则:
#   1. 高频键给最短的名字(column/name/table 占全部节点的一多半)
#   2. 大小写区分子句级与表达式级，便于人工阅读
#   3. 必须单射，否则不可逆
KEY_MAP = {
    # ---- 节点标签 ----
    "expr": "e", "cond": "c", "source": "s",
    # ---- 表达式字段 ----
    "name": "n", "table": "t", "value": "v", "args": "a",
    "left": "l", "right": "r", "operand": "m", "operands": "o",
    "distinct": "D", "quoted": "q", "table_quoted": "Y",
    "cases": "k", "when": "w", "then": "h", "else": "x",
    "to": "T", "func": "f", "frame": "R",
    "partition_by": "P", "negated": "N",
    # ---- 条件字段 ----
    "values": "V", "low": "L", "high": "U", "subquery": "b",
    # ---- 数据源字段 ----
    "join_type": "j", "on": "J", "using": "g", "alias": "A",
    # ---- 查询字段 ----
    "type": "y", "select": "S", "from": "F", "where": "W",
    "group_by": "G", "having": "H", "order_by": "O",
    "limit": "M", "offset": "X", "set_op": "p", "with": "I",
    "query": "Q", "op": "z", "dir": "d", "nulls": "u",
    "recursive": "C", "kind": "K",
    "start": "s0", "start_side": "s1", "end": "e0", "end_side": "e1",
    "exclude": "E",
}
KEY_INV = {v: k for k, v in KEY_MAP.items()}
assert len(KEY_MAP) == len(KEY_INV), "短键映射不是单射，不可逆"

# 高频枚举值也缩写。只缩写出现频次高的，低频的原样保留以免可读性太差。
VAL_MAP = {
    "column": "c", "literal": "l", "func": "f", "binop": "b",
    "compare": "C", "table": "t", "query": "q", "star": "*",
    "subquery": "s", "join": "j", "and": "&", "or": "|",
    "inner": "i", "asc": "a", "desc": "d",
}
VAL_INV = {v: k for k, v in VAL_MAP.items()}
assert len(VAL_MAP) == len(VAL_INV), "短值映射不是单射，不可逆"

# 只有这些字段的值参与缩写。绝不能碰 name/value/alias ——
# 它们装的是数据库里的真实列名和字面量，缩写会破坏语义。
VAL_FIELDS = {"expr", "cond", "source", "type", "join_type", "dir"}


def _short(node, in_val_field=None):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            nk = KEY_MAP.get(k, k)
            out[nk] = _short(v, in_val_field=k)
        return out
    if isinstance(node, list):
        return [_short(x) for x in node]
    if isinstance(node, str) and in_val_field in VAL_FIELDS:
        return VAL_MAP.get(node, node)
    return node


def _unshort(node, in_val_field=None):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            nk = KEY_INV.get(k, k)
            out[nk] = _unshort(v, in_val_field=nk)
        return out
    if isinstance(node, list):
        return [_unshort(x) for x in node]
    if isinstance(node, str) and in_val_field in VAL_FIELDS:
        return VAL_INV.get(node, node)
    return node


def dumps(ir, mode="compact"):
    """IR → 字符串。mode ∈ MODES"""
    if mode == "verbose":
        return json.dumps(ir, ensure_ascii=False)
    if mode == "compact":
        return json.dumps(ir, ensure_ascii=False, separators=(",", ":"))
    if mode == "short":
        return json.dumps(_short(ir), ensure_ascii=False, separators=(",", ":"))
    raise ValueError(f"未知 mode: {mode}，可选 {MODES}")


def loads(s, mode="compact"):
    """字符串 → IR。与 dumps 同 mode 时保证 loads(dumps(x)) == x"""
    obj = json.loads(s)
    return _unshort(obj) if mode == "short" else obj


# ---------------------------------------------------------------- 实测工具
def measure(irs, sqls, tokenizer=None):
    """对比三档的字符数与 token 数。tokenizer 为 None 时用 字符/3.2 粗估。"""
    def ntok(s):
        return len(tokenizer(s)["input_ids"]) if tokenizer else len(s) / 3.2

    rows = {}
    base = [ntok(q) for q in sqls]
    base_med = sorted(base)[len(base) // 2]
    for m in MODES:
        vals = [ntok(dumps(ir, m)) for ir in irs]
        vals.sort()
        n = len(vals)
        rows[m] = {
            "median": vals[n // 2],
            "p90": vals[int(n * .9)],
            "max": vals[-1],
            "ratio": vals[n // 2] / base_med,
        }
    return base_med, rows


def main():
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", required=True, help="coverage_report 输出(含 ir 字段)")
    ap.add_argument("--model", default=None, help="有则用真 tokenizer，否则粗估")
    ap.add_argument("--limit", type=int, default=3000)
    args = ap.parse_args()

    recs = json.loads(Path(args.cov).read_text(encoding="utf-8"))[:args.limit]
    irs = [r["ir"] for r in recs if r.get("ir")]
    sqls = [r["sql"] for r in recs if r.get("ir") and r.get("sql")]
    print(f"样本 {len(irs)} 条")

    tok = None
    if args.model:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        print(f"使用 tokenizer: {args.model}")

    # 可逆性验证 —— 这是能否使用 short 模式的前提
    print("\n可逆性验证:")
    bad = 0
    for m in MODES:
        errs = sum(1 for ir in irs if loads(dumps(ir, m), m) != ir)
        bad += errs
        print(f"  {m:<9} {'✓ 全部可逆' if errs == 0 else f'✗ {errs} 条不可逆'}")
    if bad:
        print("  ⚠ 存在不可逆，不要使用该模式！")
        return

    base, rows = measure(irs, sqls, tok)
    unit = "token" if tok else "字符/3.2"
    print(f"\n目标序列长度({unit}):")
    print(f"  {'模式':<10}{'中位':>8}{'p90':>8}{'max':>8}{'vs SQL':>10}")
    print(f"  {'SQL(基线)':<10}{base:>8.0f}{'-':>8}{'-':>8}{'1.00x':>10}")
    for m in MODES:
        r = rows[m]
        print(f"  {m:<10}{r['median']:>8.0f}{r['p90']:>8.0f}"
              f"{r['max']:>8.0f}{r['ratio']:>9.2f}x")

    v, c, s = rows["verbose"]["ratio"], rows["compact"]["ratio"], rows["short"]["ratio"]
    print(f"\n压缩收益: verbose→compact 省 {(1-c/v)*100:.0f}%，"
          f"→short 再省 {(1-s/c)*100:.0f}%，合计省 {(1-s/v)*100:.0f}%")
    print("\n建议:")
    print("  · compact 是无脑选择(纯去空格，可读性不变)")
    print(f"  · short 把倍数压到 {s:.2f}x，但偏离预训练分布，需要作为消融验证")
    print("  · 序列化格式是受控变量，换档必须重新训练")


if __name__ == "__main__":
    main()
