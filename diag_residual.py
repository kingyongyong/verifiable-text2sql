"""论文 5.3 节：约束之后错误去了哪里、还剩什么。

用法：PYTHONIOENCODING=utf-8 python diag_residual.py .
读取 v12/ex/（标准执行准确率口径的逐条报告），不执行任何查询。报告目录依次取环境变量 REPORTS、
仓库的 results/reports、开发目录的 ../out：
1. 被拦截错误的去向：无约束组（A、C）判为列名幻觉的预测，在对应约束组（F、D）中归入哪一类；
2. D 组残留的列归属错误中，有多少是因为列所属的表没有出现在任何外层作用域的 FROM 子句中；
3. D 组与 E 组的输出能否解析为 JSON、能否以严格模式编译。
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

CODE = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(CODE))
import supp_analysis as A                                     # noqa: E402
from compiler import compile_json                             # noqa: E402

OUT = (Path(os.environ["REPORTS"]) if os.environ.get("REPORTS")
       else next((p for p in (CODE / "results/reports", CODE.parent / "out") if p.is_dir()), CODE.parent / "out"))
EX = [OUT / "v12" / "ex"]
OK, HALLUC, WRONG = "ok", "col_not_exist", "col_wrong_table"


def reports(ds, group):
    return [A.find(EX, A.tag(ds, group, s)) for s in A.SEEDS]


def from_tables(src, acc):
    if isinstance(src, dict):
        if src.get("source") == "table":
            acc.add(str(src["name"]).lower())
        elif src.get("source") == "join":
            from_tables(src.get("left"), acc)
            from_tables(src.get("right"), acc)


def out_of_scope(ir):
    """列节点所属的表不在其自身及外层查询的 FROM 中。"""
    miss = []

    def walk(n, scopes):
        if isinstance(n, dict):
            if n.get("type") == "query" or "select" in n:
                acc = set()
                from_tables(n.get("from"), acc)
                scopes = scopes + [acc]
            t = n.get("table")
            if n.get("expr") == "column" and t and not any(str(t).lower() in s for s in scopes):
                miss.append((t, n["name"]))
            for v in n.values():
                walk(v, scopes)
        elif isinstance(n, list):
            for v in n:
                walk(v, scopes)

    walk(ir, [])
    return miss


def main():
    total, bird = Counter(), Counter()
    for ds in ("bird", "spider"):
        for free, constrained in (("A", "F"), ("C", "D")):
            for x, y in zip(reports(ds, free), reports(ds, constrained)):
                c = Counter(q["category"] for p, q in zip(x, y) if p["category"] == HALLUC)
                total += c
                if ds == "bird":
                    bird += c
    n = sum(total.values())
    bad = total["result_mismatch"] + total["order_mismatch"]
    print(f"1. 列名幻觉 {n} 条 → 正确 {total[OK]}（{total[OK] / n:.1%}），结果不符 {bad}（{bad / n:.1%}），"
          f"结构性错误 {n - total[OK] - bad}；BIRD 转为正确 {bird[OK]}/{sum(bird.values())}"
          f"（{bird[OK] / sum(bird.values()):.1%}）")

    for g in "DE":
        cause, usable = Counter(), Counter()
        for ds in ("bird", "spider"):
            for rep in reports(ds, g):
                for r in rep:
                    try:
                        ir = json.loads(r["pred"])
                    except ValueError:
                        usable["无法解析"] += 1
                        continue
                    try:
                        compile_json(ir, strict=True)
                        usable["可编译"] += 1
                    except Exception as e:                    # noqa: BLE001
                        usable[f"无法编译：{e}"] += 1
                    if r["category"] == WRONG:
                        cause["所属表不在 FROM 中" if out_of_scope(ir) else "其他"] += 1
        m = sum(cause.values())
        print(f"2. {g} 组残留列归属错误 {m} 条：所属表不在 FROM 中 {cause['所属表不在 FROM 中']}"
              f"（{cause['所属表不在 FROM 中'] / m:.1%}）")
        print(f"3. {g} 组输出 {sum(usable.values())} 条：", dict(usable))


if __name__ == "__main__":
    main()
