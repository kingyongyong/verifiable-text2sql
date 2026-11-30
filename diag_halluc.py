"""诊断约束解码下仍出现的 schema_halluc —— 到底是语法漏了还是评测误判"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from jsonschema import Draft202012Validator as V

OUT = Path(os.environ["OUT"])
rep = json.loads((OUT / "report_d_test.detail.json").read_text(encoding="utf-8"))
bad = [r for r in rep if r["category"] == "schema_halluc"]
print(f"schema_halluc: {len(bad)} 条\n" + "=" * 70)

for r in bad:
    db = r["db_id"]
    print(f"\ndb={db}")
    print(f"  评测判缺失: {r.get('detail')}")
    print(f"  生成SQL   : {(r.get('pred_sql') or '')[:200]}")

    # 关键:把模型的输出拿去过一遍语法，看语法到底认不认
    ir = json.loads(r["pred"]) if r.get("pred", "").strip().startswith("{") else None
    if ir is None:
        print("  (无法解析 pred)")
        continue
    for tag in ("", ".loose"):
        f = OUT / "grammars" / f"{db}{tag}.schema.json"
        if not f.exists():
            continue
        errs = list(V(json.loads(f.read_text(encoding="utf-8"))).iter_errors(ir))
        name = "严格档" if tag == "" else "宽松档"
        print(f"  {name}语法: {'✗ 拒绝(说明语法本该挡住 → 约束解码没生效)' if errs else '✓ 接受(说明语法漏了这个列)'}")

    # 把 IR 里所有列名摘出来，和库 schema 对照
    cols = []
    def walk(n):
        if isinstance(n, dict):
            if n.get("expr") == "column":
                cols.append((n.get("table"), n.get("name")))
            for v in n.values(): walk(v)
        elif isinstance(n, list):
            for v in n: walk(v)
    walk(ir)
    tabs = json.loads((Path(os.environ["DATA"]) / "bird/dev_tables.json")
                      .read_text(encoding="utf-8"))
    sch = next(d for d in tabs if d["db_id"] == db)
    real = {c.lower() for _, c in sch["column_names_original"] if _ >= 0}
    print(f"  IR 中的列引用:")
    for t, c in cols:
        mark = "✓在库中" if (c or "").lower() in real else "✗ 不在库中"
        print(f"      {str(t)+'.' if t else ''}{c}  {mark}")
