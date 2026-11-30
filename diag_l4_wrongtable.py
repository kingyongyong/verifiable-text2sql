"""
诊断 D-L4 残留的 col_wrong_table。
区分三种成因，决定这是 L4 实现缺陷还是 L4 的固有边界。
用法: python diag_l4_wrongtable.py
"""
import json, os
from collections import Counter
from pathlib import Path

OUT, DATA = Path(os.environ["OUT"]), Path(os.environ["DATA"])
rep = json.loads((OUT / "report_d_l4.detail.json").read_text(encoding="utf-8"))
bad = [r for r in rep if r["category"] == "col_wrong_table"]
tabs = {d["db_id"]: d for d in json.loads(
    (DATA / "bird/dev_tables.json").read_text(encoding="utf-8"))}


def schema_of(db):
    d = tabs[db]; tl = d["table_names_original"]
    by = {}
    for tid, c in d["column_names_original"]:
        if tid >= 0:
            by.setdefault(tl[tid].lower(), set()).add(c.lower())
    return by


def from_tables(src, out):
    if not isinstance(src, dict): return
    k = src.get("source")
    if k == "table": out.add(src["name"].lower())
    elif k == "join":
        from_tables(src.get("left"), out); from_tables(src.get("right"), out)
    elif k == "subquery":
        q = src.get("query") or {}
        if q.get("from"): from_tables(q["from"], out)


def cols(n, out):
    if isinstance(n, dict):
        if n.get("expr") == "column":
            out.append((n.get("table"), n.get("name")))
        for v in n.values(): cols(v, out)
    elif isinstance(n, list):
        for v in n: cols(v, out)


kinds = Counter(); ex = {}
for r in bad:
    try: ir = json.loads(r["pred"])
    except Exception: kinds["pred不可解析"] += 1; continue
    by = schema_of(r["db_id"])
    ft = set(); 
    if ir.get("from"): from_tables(ir["from"], ft)
    cs = []; cols(ir, cs)

    kind = "其他"
    detail = ""
    for t, c in cs:
        if not t or not c: continue
        tl, cl = t.lower(), c.lower()
        if tl not in by:
            kind = "① table 不是真实表名(CTE/子查询别名)"; detail = f"{t}.{c}"; break
        if cl not in by[tl]:
            kind = "② 列不属于该表 → L4 语法本该拦住！"; detail = f"{t}.{c}"; break
        if tl not in ft:
            kind = "③ (table,col) 合法但该表不在 FROM 里 → 需 L5"; detail = f"{t}.{c}  FROM={sorted(ft)}"; break
    kinds[kind] += 1
    if kind not in ex: ex[kind] = []
    if len(ex[kind]) < 3:
        ex[kind].append((r["db_id"], detail, (r.get("pred_sql") or "").replace("\n"," ")[:150]))

bar = "=" * 76
print(f"{bar}\nD-L4 残留 col_wrong_table: {len(bad)} 条\n{bar}\n")
for k, v in kinds.most_common():
    print(f"  {k:<44}{v:>5}  ({v/len(bad)*100:5.1f}%)")
for k, arr in ex.items():
    print(f"\n【{k}】")
    for db, d, sql in arr:
        print(f"  db={db}  {d}")
        print(f"    {sql}")
print(f"\n{bar}")
print("判读:")
print("  ② 占多数 → L4 语法有洞，必须修")
print("  ③ 占多数 → L4 的固有边界(列-表绑定 ≠ 表在 FROM 中)，")
print("             需要解码时跟踪 FROM 状态(L5)，PICARD 靠增量解析器做到")
print("  ① 占多数 → 派生表边界，已知 limitation")
print(bar)
