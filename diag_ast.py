"""精确定位 AST 往返差异。用法: python diag_ast.py cov_bird_dev_l4.json"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

recs = json.loads(Path(sys.argv[1] if len(sys.argv) > 1
                       else "cov_bird_dev_l4.json").read_text(encoding="utf-8"))
diff = [r for r in recs if r.get("ast_match") is False]
print(f"AST 不一致: {len(diff)} 条\n" + "=" * 78)


def ctx_diff(a, b, w=60):
    """定位第一处不同，返回两侧上下文和差异token。"""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    lo = max(0, i - w // 2)
    # 尝试提取差异处的"词"
    ta = re.match(r"[\w`\"'().*]+", a[i:]) if i < len(a) else None
    tb = re.match(r"[\w`\"'().*]+", b[i:]) if i < len(b) else None
    return (a[lo:i + w], b[lo:i + w],
            (ta.group() if ta else ""), (tb.group() if tb else ""))


kinds = Counter()
shown = Counter()
for r in diff:
    g, p = r.get("ast_gold", ""), r.get("ast_gen", "")
    ga, pa, ta, tb = ctx_diff(g, p)
    # 归类
    if ta and tb and ta.lower() == tb.lower():
        k = "大小写"
    elif not ta or not tb:
        k = "一侧缺失内容"
    elif ta.replace('"', "").replace("`", "") == tb.replace('"', "").replace("`", ""):
        k = "引号"
    elif re.fullmatch(r"-?\d+(\.\d+)?", ta or "") and re.fullmatch(r"-?\d+(\.\d+)?", tb or ""):
        k = "数值格式"
    elif "cast" in ta.lower() or "cast" in tb.lower():
        k = "CAST 相关"
    elif ta.lower() in ("distinct", "all") or tb.lower() in ("distinct", "all"):
        k = "DISTINCT/ALL"
    else:
        k = f"其他: {ta[:18]!r} vs {tb[:18]!r}"
    kinds[k] += 1
    if shown[k] < 2:
        shown[k] += 1
        print(f"\nid={r['id']} db={r['db_id']}  [{k}]")
        print(f"  gold …{ga}")
        print(f"  gen  …{pa}")

print("\n" + "=" * 78 + "\n分类统计:")
for k, v in kinds.most_common(15):
    print(f"  x{v:<4} {k}")
