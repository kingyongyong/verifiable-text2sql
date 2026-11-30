"""
方言可移植性验证 (verify_dialects.py)
======================================

**这是本方案相对已有工作的核心差异化实验**

生成 SQL 的路线里方言绑死在模型输出上;做约束解码的工作(如 PICARD)
还要为每种方言重写增量解析器。本方案的 IR 不含方言信息 ——
一个模型、一份训练数据、一套语法，编译器换后端即可通吃多种数据库。

对国内中小企业(SQLite / MySQL / 达梦 / 人大金仓混用)是真实痛点。

本脚本在全量 gold IR 上量化这个能力:

  ① 编译成功率  —— 同一份 IR 能否编译到各方言(不支持的函数会失败)
  ② 语法合法性  —— 用 sqlglot 按目标方言解析，确认不是"编出来但跑不了"
  ③ 差异分析    —— 哪些 IR 节点触发了方言改写(布尔降级/函数映射/分页语法)
  ④ 失败归因    —— 哪些函数在哪些方言上没有对应实现

用法:
  python verify_dialects.py cov_bird_dev_l4.json
  python verify_dialects.py cov_*_l4.json --out dialect_report.json
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sqlglot                                          # noqa: E402
from compiler import compile_json, DIALECTS             # noqa: E402

# 本项目方言名 → sqlglot 的方言标识(用于语法验证)
SQLGLOT_DIALECT = {"sqlite": "sqlite", "mysql": "mysql",
                   "postgres": "postgres", "mssql": "tsql"}
TARGETS = ["sqlite", "mysql", "postgres", "mssql"]


def walk(node, fn):
    if isinstance(node, dict):
        fn(node)
        for v in node.values():
            walk(v, fn)
    elif isinstance(node, list):
        for v in node:
            walk(v, fn)


def ir_features(ir):
    """标记这条 IR 触发了哪些方言敏感点。"""
    feats = set()

    def visit(n):
        if n.get("expr") == "cond":
            feats.add("布尔当数值")
        if n.get("cond") == "truthy":
            feats.add("truthy条件")
        if n.get("expr") == "func":
            feats.add(f"func:{n.get('name')}")
        if n.get("offset") is not None:
            feats.add("OFFSET分页")
        if n.get("nulls"):
            feats.add("NULLS修饰符")
    walk(ir, visit)
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="cov_*.json(含 ir 字段)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="dialect_report.json")
    ap.add_argument("--no-syntax-check", action="store_true",
                    help="跳过 sqlglot 语法验证(快很多)")
    args = ap.parse_args()

    recs = []
    for f in args.files:
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            if r.get("ir"):
                recs.append((Path(f).stem, r))
    if args.limit:
        recs = recs[:args.limit]

    bar = "=" * 76
    print(f"{bar}\n方言可移植性验证  ({len(recs)} 条 gold IR × {len(TARGETS)} 方言)\n{bar}")

    ok = Counter()
    syn_ok = Counter()
    fail_reason = defaultdict(Counter)
    rewritten = Counter()          # 各方言下 SQL 与 sqlite 不同的条数
    feat_total = Counter()
    examples = defaultdict(list)

    for src, r in recs:
        ir = r["ir"]
        for f in ir_features(ir):
            feat_total[f] += 1
        base = None
        for d in TARGETS:
            try:
                sql = compile_json(ir, d, strict=True)
                ok[d] += 1
                if d == "sqlite":
                    base = sql
                elif base is not None and sql != base:
                    rewritten[d] += 1
                    if len(examples[d]) < 3 and (
                            "CASE WHEN" in sql and "CASE WHEN" not in base
                            or "FETCH NEXT" in sql):
                        examples[d].append((r.get("sql", "")[:90],
                                            base.replace("\n", " ")[:90],
                                            sql.replace("\n", " ")[:90]))
                if not args.no_syntax_check:
                    try:
                        sqlglot.parse_one(sql, read=SQLGLOT_DIALECT[d])
                        syn_ok[d] += 1
                    except Exception as e:
                        fail_reason[d][f"语法: {str(e)[:60]}"] += 1
            except Exception as e:
                msg = str(e)
                key = msg[:70] if "不支持函数" in msg else f"{type(e).__name__}: {msg[:50]}"
                fail_reason[d][key] += 1

    n = len(recs)
    print(f"\n{'方言':<10}{'编译成功':>12}{'语法合法':>12}{'与SQLite不同':>14}")
    for d in TARGETS:
        s = f"{syn_ok[d]}/{n} ({syn_ok[d]/n*100:.2f}%)" if not args.no_syntax_check else "-"
        print(f"{d:<10}{ok[d]}/{n} ({ok[d]/n*100:5.2f}%){s:>14}"
              f"{rewritten[d]:>10} ({rewritten[d]/n*100:.1f}%)")

    print(f"\n{bar}\n方言敏感特征分布(触发改写的原因)\n{bar}")
    for f, c in feat_total.most_common(20):
        print(f"  {f:<26}{c:>7}  ({c/n*100:5.2f}%)")

    if any(fail_reason.values()):
        print(f"\n{bar}\n失败归因\n{bar}")
        for d in TARGETS:
            if fail_reason[d]:
                print(f"\n{d}:")
                for k, c in fail_reason[d].most_common(8):
                    print(f"  x{c:<5} {k}")

    for d in TARGETS[1:]:
        if examples[d]:
            print(f"\n{bar}\n{d} 的改写样例\n{bar}")
            for gold, a, b in examples[d][:2]:
                print(f"  gold  : {gold}")
                print(f"  sqlite: {a}")
                print(f"  {d:<6}: {b}\n")

    rep = {"n": n,
           "compile_ok": {d: ok[d] for d in TARGETS},
           "syntax_ok": {d: syn_ok[d] for d in TARGETS},
           "rewritten_vs_sqlite": {d: rewritten[d] for d in TARGETS},
           "features": dict(feat_total),
           "failures": {d: dict(fail_reason[d]) for d in TARGETS}}
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"\n报告已写入: {args.out}")
    print(f"\n{bar}")
    print("论文表述参考:")
    print(f"  同一份 IR 无需任何修改即可编译到 {len(TARGETS)} 种 SQL 方言，")
    print(f"  在 {n} 条 gold IR 上编译成功率 "
          f"{min(ok[d] for d in TARGETS)/n*100:.2f}%–"
          f"{max(ok[d] for d in TARGETS)/n*100:.2f}%。")
    print("  方言差异由编译器承担(布尔语义降级、函数映射、分页语法)，")
    print("  模型与训练数据完全不感知目标数据库类型。")
    print(bar)


if __name__ == "__main__":
    main()
