"""
诊断 D 组残留的 col_not_exist (diag_d.py)
==========================================

约束解码(L3)本应让"库中不存在的列"在语法上不可达。D 组仍有 3.00%，
必须查清是哪一类:

  ① aliasref 逃生口  —— 语法在 order_by/group_by 顶层允许任意字符串
                        (为支持 ORDER BY <SELECT别名>)，模型在那里写了假列
  ② 分类误判        —— 执行期 SQLite 报 "no such column"，被归为真幻觉，
                        但实际是作用域问题(别名不在 FROM 里)=归属错
  ③ 约束未生效      —— 语法本该拒绝却放行了，说明语法有洞或没挂上

处理方式完全不同:
  ① 修语法(收紧 aliasref) 或 如实写进 limitation
  ② 修 eval_harness 的分类逻辑，数字会自动降下来
  ③ 严重，必须查约束解码的接入

用法: python diag_d.py
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jsonschema import Draft202012Validator as V

OUT = Path(os.environ["OUT"])
DATA = Path(os.environ["DATA"])
rep = json.loads((OUT / "report_d_raw.detail.json").read_text(encoding="utf-8"))
bad = [r for r in rep if r["category"] == "col_not_exist"]

tabs = {d["db_id"]: d for d in json.loads(
    (DATA / "bird/dev_tables.json").read_text(encoding="utf-8"))}


def db_cols(db_id):
    d = tabs[db_id]
    tl = d["table_names_original"]
    allc, by = set(), {}
    for tid, c in d["column_names_original"]:
        if tid < 0:
            continue
        allc.add(c.lower())
        by.setdefault(tl[tid].lower(), set()).add(c.lower())
    return allc, by, {t.lower() for t in tl}


def collect_cols(node, path="$", out=None):
    """收集 IR 里所有列引用及其所在路径。"""
    if out is None:
        out = []
    if isinstance(node, dict):
        if node.get("expr") == "column":
            out.append((path, node.get("table"), node.get("name")))
        for k, v in node.items():
            collect_cols(v, f"{path}.{k}", out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            collect_cols(v, f"{path}[{i}]", out)
    return out


bar = "=" * 74
print(f"{bar}\nD 组残留 col_not_exist 诊断  ({len(bad)} 条)\n{bar}")

kinds = Counter()
samples = {}

for r in bad:
    db = r["db_id"]
    allc, by, tabnames = db_cols(db)
    detail = r.get("detail", "")

    # 先判断是不是"执行期才发现"的 —— 静态检查没抓到，说明列名本身在库里
    static_caught = "column[" in detail or detail.startswith("table:")

    ir = None
    try:
        ir = json.loads(r.get("pred", ""))
    except Exception:
        pass

    kind = None
    evidence = ""

    if not static_caught:
        # 执行期报错。看报的是哪个列，它在不在库里
        kind = "② 执行期报错(疑似作用域/归属问题)"
        evidence = detail[:110]
    elif ir is not None:
        cols = collect_cols(ir)
        fake = [(p, t, n) for p, t, n in cols
                if n and n.lower() not in allc]
        if not fake:
            # 列名都在库里 → 静态检查报的是表名或归属
            kind = "② 列名均在库中(表幻觉或归属误判)"
            evidence = detail[:110]
        else:
            # 确实有库里没有的列名 —— 看它出现在哪
            p, t, n = fake[0]
            in_alias_slot = (".order_by[" in p or ".group_by[" in p) and \
                            p.count(".expr") <= 2
            kind = ("① aliasref 逃生口" if in_alias_slot
                    else "③ 约束未生效(严格位置出现假列)")
            evidence = f"{n!r} @ {p}"
    else:
        kind = "?? pred 无法解析"
        evidence = (r.get("pred") or "")[:80]

    kinds[kind] += 1
    samples.setdefault(kind, []).append((r["db_id"], evidence,
                                         (r.get("pred_sql") or "")[:150]))

print("\n分类统计:")
for k, v in kinds.most_common():
    print(f"  {k:<36}{v:>5}  ({v/len(bad)*100:5.1f}%)")

print("\n样例:")
for k, arr in samples.items():
    print(f"\n【{k}】")
    for db, ev, sql in arr[:3]:
        print(f"  db={db}")
        print(f"    证据: {ev}")
        print(f"    SQL : {sql}")

# ---- 对 ③ 类做终极验证:把 IR 拿去过语法 ----
sev = samples.get("③ 约束未生效(严格位置出现假列)", [])
if sev:
    print(f"\n{bar}\n③ 类终极验证:把这些 IR 拿去过语法\n{bar}")
    checked = 0
    for r in bad:
        try:
            ir = json.loads(r["pred"])
        except Exception:
            continue
        f = OUT / "grammars" / f"{r['db_id']}.schema.json"
        if not f.exists():
            continue
        errs = list(V(json.loads(f.read_text(encoding="utf-8"))).iter_errors(ir))
        if errs:
            print(f"  db={r['db_id']} 语法拒绝 → 说明约束解码没挂上!")
            checked += 1
            if checked >= 3:
                break
    if checked == 0:
        print("  所有 IR 语法都接受 → 约束解码生效，是语法本身有洞")

print(f"\n{bar}")
print("结论指引:")
print("  ① 占多数 → 收紧 aliasref(代价:ORDER BY 别名不可用)，或写进 limitation")
print("  ② 占多数 → 修 eval_harness 分类逻辑，真幻觉数字会自动降到接近 0")
print("  ③ 占多数 → 约束解码接入有问题，必须先修")
print(bar)
