"""把 D-L4 里判为归属错的 IR 拿去过 L4 语法，定位是语法有洞还是 xgrammar 没执行。"""
import json, os
from collections import Counter
from pathlib import Path
from jsonschema import Draft202012Validator as V

OUT = Path(os.environ["OUT"])
rep = json.loads((OUT / "report_d_l4.detail.json").read_text(encoding="utf-8"))
bad = [r for r in rep if r["category"] == "col_wrong_table"]

cache = {}
def sch(db):
    if db not in cache:
        f = OUT / "grammars_l4" / f"{db}.l4.schema.json"
        if not f.exists():
            f = OUT / "grammars_l4" / f"{db}.schema.json"
            print(f"⚠ 用的是 {f.name}（L4 档文件不存在！）")
        cache[db] = V(json.loads(f.read_text(encoding="utf-8")))
    return cache[db]

c = Counter(); ex = []
for r in bad:
    try: ir = json.loads(r["pred"])
    except Exception: c["pred不可解析"] += 1; continue
    errs = list(sch(r["db_id"]).iter_errors(ir))
    if errs:
        c["语法拒绝 → xgrammar 没执行约束"] += 1
    else:
        c["语法接受 → 语法本身有洞"] += 1
        if len(ex) < 4:
            ex.append((r["db_id"], (r.get("pred_sql") or "").replace("\n"," ")[:130]))

bar = "=" * 72
print(f"{bar}\n{len(bad)} 条归属错 × L4 语法\n{bar}")
for k, v in c.most_common():
    print(f"  {k:<38}{v:>5}  ({v/len(bad)*100:5.1f}%)")

# 关键验证：手工构造一个明确的归属错，看语法认不认
print(f"\n{bar}\n对照实验:手工构造归属错\n{bar}")
probe = {"type": "query",
         "select": [{"expr": {"expr": "column", "table": "satscores",
                              "name": "CDSCode"}}],
         "from": {"source": "table", "name": "satscores"}}
errs = list(sch("california_schools").iter_errors(probe))
print(f"  satscores.CDSCode(CDSCode 属于 schools): "
      f"{'✅ 语法拒绝' if errs else '❌ 语法接受 —— 有洞'}")

# 看派生表分支是否吞掉了一切
f = OUT / "grammars_l4" / "california_schools.l4.schema.json"
if f.exists():
    js = json.loads(f.read_text(encoding="utf-8"))
    col_branches = [b for b in js["$defs"]["expr"]["anyOf"]
                    if b.get("properties", {}).get("expr", {}).get("const") == "column"]
    print(f"\n  column 分支数: {len(col_branches)}")
    for b in col_branches:
        t = b["properties"].get("table", {})
        n = b["properties"].get("name", {})
        print(f"    table={str(t.get('pattern') or t.get('type'))[:52]}")
        print(f"      name={str(n.get('pattern') or n.get('type'))[:52]}")
if ex:
    print(f"\n{bar}\n语法接受的样例\n{bar}")
    for db, s in ex: print(f"  db={db}\n    {s}")
