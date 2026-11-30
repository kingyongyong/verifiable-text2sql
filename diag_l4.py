"""诊断 L4 改造引入的退化。用法: python diag_l4.py cov_bird_dev_l4.json"""
import json
import sys
from collections import Counter
from pathlib import Path

f = sys.argv[1] if len(sys.argv) > 1 else "cov_bird_dev_l4.json"
recs = json.loads(Path(f).read_text(encoding="utf-8"))
bar = "=" * 74

# ---------- ① 2 条 FAIL ----------
fails = [r for r in recs if r.get("class") == "FAIL"]
print(f"{bar}\n① FAIL: {len(fails)} 条\n{bar}")
for r in fails:
    print(f"\nid={r['id']} db={r['db_id']} stage={r.get('stage')}")
    print(f"  err : {r.get('error')}")
    print(f"  gold: {(r.get('sql') or '')[:200]}")
    print(f"  gen : {(r.get('gen_sql') or '')[:200]}")

# ---------- ② 23 条 AST 不一致 ----------
diff = [r for r in recs if r.get("ast_match") is False]
print(f"\n{bar}\n② AST 不一致: {len(diff)} 条\n{bar}")


def first_diff(a, b):
    """找出两段规范化 SQL 第一处不同，给出上下文。"""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    lo = max(0, i - 45)
    return f"...{a[lo:i+45]}", f"...{b[lo:i+45]}"


kinds = Counter()
for r in diff:
    g, p = r.get("ast_gold", ""), r.get("ast_gen", "")
    ga, pa = first_diff(g, p)
    # 粗分类
    if "unresolved" in json.dumps(r.get("notes", [])):
        k = "含 unresolved 列"
    elif len(g) != len(p) and abs(len(g) - len(p)) > 20:
        k = "长度差异大(结构变化)"
    else:
        k = "局部差异"
    kinds[k] += 1
    if kinds[k] <= 3:
        print(f"\nid={r['id']} db={r['db_id']}  [{k}]")
        print(f"  gold: {ga}")
        print(f"  gen : {pa}")
        nt = [n for n in r.get("notes", []) if n["kind"].startswith("unresolved")]
        if nt:
            print(f"  notes: {[n['detail'] for n in nt[:4]]}")
print("\n分类:", dict(kinds))

# ---------- ③ unresolved 的影响面 ----------
print(f"\n{bar}\n③ unresolved 统计\n{bar}")
kc = Counter()
affected = 0
for r in recs:
    ns = [n for n in r.get("notes", []) if n["kind"].startswith("unresolved")]
    if ns:
        affected += 1
    for n in ns:
        kc[n["kind"]] += 1
print(f"受影响样本: {affected}/{len(recs)} = {affected/len(recs)*100:.2f}%")
print(f"note 计数  : {dict(kc)}")

# 这些未解析的名字里，有多少其实是真实列(说明解析逻辑漏了)
bad = [r for r in recs if r.get("ast_match") is False or r.get("class") == "FAIL"]
names = Counter()
for r in recs:
    for n in r.get("notes", []):
        if n["kind"] == "unresolved_bare_column":
            names[n["detail"]] += 1
print(f"\n未解析的裸列名 Top20:")
for k, v in names.most_common(20):
    print(f"  {k:<26} x{v}")
print("\n判断:")
print("  · 名字像 rnk/cnt/xxx_count/xxx_seconds → SELECT别名或CTE派生列，正常")
print("  · 名字像 School/year/date/raceId      → 真实列却没解析到，解析逻辑有漏洞")
