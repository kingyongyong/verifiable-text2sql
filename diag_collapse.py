"""诊断 D-L4-fixed 的崩塌:对比约束前后的输出形态。"""
import json, os
from collections import Counter
from pathlib import Path

OUT = Path(os.environ["OUT"])
old = [json.loads(l) for l in (OUT/"preds_d_l4.jsonl").open(encoding="utf-8")]
new = [json.loads(l) for l in (OUT/"preds_d_l4v2.jsonl").open(encoding="utf-8")]
det = json.loads((OUT/"report_d_l4v2.detail.json").read_text(encoding="utf-8"))

bar = "=" * 78
print(f"{bar}\n输出形态对比 (L3约束 vs 真L4约束)\n{bar}")
for i in (0, 3, 7):
    print(f"\n--- 第 {i} 条  db={old[i]['db_id']} ---")
    print(f"gold  : {old[i]['gold_sql'][:130]}")
    print(f"L3约束: {old[i]['pred'][:230]}")
    print(f"L4约束: {new[i]['pred'][:230]}")

# 统计 column 节点里带不带 table
def cols(n, out):
    if isinstance(n, dict):
        if n.get("expr") == "column":
            out.append("有table" if n.get("table") else "裸列")
        for v in n.values(): cols(v, out)
    elif isinstance(n, list):
        for v in n: cols(v, out)

print(f"\n{bar}\ncolumn 节点是否带 table 限定\n{bar}")
for tag, arr in (("L3约束(旧)", old), ("L4约束(新)", new)):
    c = Counter()
    for r in arr:
        try: ir = json.loads(r["pred"])
        except Exception: c["无法解析"] += 1; continue
        cs = []; cols(ir, cs); c.update(cs)
    tot = sum(v for k, v in c.items() if k != "无法解析")
    print(f"  {tag}: " + "  ".join(
        f"{k}={v}({v/max(tot,1)*100:.1f}%)" for k, v in c.most_common()))

print(f"\n{bar}\nexec_error 的具体报错 Top10\n{bar}")
errs = Counter()
for r in det:
    if r["category"] == "exec_error":
        m = (r.get("detail") or "")[:70]
        errs[m] += 1
for k, v in errs.most_common(10):
    print(f"  x{v:<5} {k}")
