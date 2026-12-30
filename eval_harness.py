"""
共享评测框架 (eval_harness.py)
================================

**为什么要有这个文件**

A/B/C/D/F 五组实验的对比成立,前提是评测口径**完全一致**。
若每组各写一套打分逻辑,C 组比 B 组高 2 个点你永远不知道是 IR 的功劳
还是打分脚本的差异。这套代码被复用 6 次,一次做对。

**它做什么**

输入 predictions.jsonl,每行:
    {
      "db_id": "california_schools",
      "question": "...",
      "gold_sql": "SELECT ...",
      "pred": "SELECT ..."  或  IR 的 JSON 字符串,
      "pred_type": "sql" | "ir",
      "difficulty": "simple"|"moderate"|"challenging"  (可选)
      "split": "devin" | "devood"                      (可选)
      "latency_ms": 1234                                (可选)
      "out_tokens": 210                                 (可选)
    }

输出:
  · EX(执行等价,多重集)          —— 主指标
  · EX-ordered(gold 含 ORDER BY 时) —— 强指标
  · 误差分类(见 ERROR_TAXONOMY)
  · 分难度 / 分域内域外 / 分数据集
  · 成本:token 中位数、P50/P95 延迟
  · 静态校验命中率(B/C 组共用同一套逻辑,保证公平)
  · IR 级细粒度(pred_type=ir 时):子句 F1、树编辑距离

用法:
  # 纯打分
  python eval_harness.py --pred preds_a0.jsonl --db-root bird/dev_databases \\
      --tables bird/dev_tables.json --out report_a0.json

  # 带静态校验(B/C 组)
  python eval_harness.py --pred preds_c.jsonl --db-root bird/dev_databases \\
      --tables bird/dev_tables.json --static-check --out report_c.json

  # 多组对比
  python eval_harness.py --compare report_a0.json report_a.json report_b.json report_c.json

**--sqlite-dq(论文采用)**

SQLite 中，双引号包裹、且解析不到任何列的标记是字符串字面量(Spider gold 约 20%
依赖这一回退)。sqlglot 不看模式，一律当作列引用，静态检查于是在执行前把
`WHERE country = "France"` 判为 col_not_exist。开启 --sqlite-dq 后，不带表限定、
以双引号出现、且不是库中任何列名的引用不再计为缺失，交给执行比对判定；规则与
govern_bench_rw.repair_quoted_literals(论文 6.1 节对 R2 的修正)相同。
不开时行为与此前逐字一致(旧报告可复现)。repair_loop.py 有同名开关，须与评分保持一致。
论文主指标为标准执行准确率：本脚本评分后，再用 exec_only.py 对静态检查判错的样本补做执行比对。
"""
import argparse
import json
import re
import sqlite3
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).parent))
from compiler import compile_json, SQLCompileError          # noqa: E402
from coverage_report import ast_equivalent                   # noqa: E402
try:
    from ir_lint import lint_ir
except ImportError:
    def lint_ir(ir, allow_raw=False):
        return []


# ============================================================ 误差分类
# 顺序即优先级:一条样本只归入第一个命中的类别
ERROR_TAXONOMY = [
    ("ok",              "执行结果与 gold 一致"),
    ("parse_error",     "输出无法解析(IR 非合法 JSON / SQL 非合法语法)"),
    ("noncanonical",    "IR 非规范形(仅 pred_type=ir)"),
    ("compile_error",   "IR 合法但无法编译成 SQL"),
    ("col_not_exist",   "引用了库中根本不存在的表/列 —— 真幻觉(L3 约束消除)"),
    ("col_wrong_table",  "列存在但不属于所引用的表 —— 归属错(需 L4 约束)"),
    ("static_invalid",  "静态校验失败(GROUP BY 覆盖/类型等)"),
    ("exec_error",      "SQL 执行报错(非幻觉类)"),
    ("empty_result",    "执行成功但返回空集而 gold 非空"),
    ("result_mismatch", "执行成功但结果集不同 —— 语义错误"),
    ("order_mismatch",  "结果集相同但行序不同(gold 含 ORDER BY)"),
    ("gold_broken",     "gold 自身报错/超时,该样本不计分"),
]


# ============================================================ Schema
def load_schemas(paths):
    out = {}
    for p in paths:
        for db in json.loads(Path(p).read_text(encoding="utf-8")):
            tnames = [t.lower() for t in db["table_names_original"]]
            cols = defaultdict(set)
            for tid, col in db["column_names_original"]:
                if tid >= 0:
                    cols[tnames[tid]].add(col.lower())
            out[db["db_id"]] = {"tables": set(tnames), "cols": dict(cols),
                                "all_cols": {c for s in cols.values() for c in s}}
    return out


def _collect_valid_names(tree):
    """收集所有"看起来像列引用、但其实是合法别名"的标识符。

    三类都必须排除，否则会把合法 SQL 误判成幻觉:
      ① SELECT 别名  —— SQLite 允许 ORDER BY/GROUP BY/HAVING 引用它
                         SELECT AVG(x) AS avg_x ... ORDER BY avg_x
      ② CTE 名与其列别名
      ③ FROM 子查询别名及其内部投影的列名

    实测:BIRD dev 前 20 条里 6 条被判幻觉，其中 3 条是 SELECT 别名误报。
    幻觉率是本项目要报 0.0% 的核心指标，误报会直接毁掉对照。
    """
    names, virtual_tables = set(), set()

    for sel in tree.find_all(exp.Select):
        for item in sel.expressions:
            if isinstance(item, exp.Alias) and item.alias:
                names.add(item.alias.lower())          # ①

    for cte in tree.find_all(exp.CTE):
        if cte.alias:
            virtual_tables.add(cte.alias.lower())      # ②
        for c in (cte.args.get("alias").columns
                  if cte.args.get("alias") else []) or []:
            names.add(c.name.lower())

    for sq in tree.find_all(exp.Subquery):
        if sq.alias:
            virtual_tables.add(sq.alias.lower())       # ③
            inner = sq.this
            if isinstance(inner, exp.Select):
                for item in inner.expressions:
                    nm = item.alias if isinstance(item, exp.Alias) else \
                         (item.name if hasattr(item, "name") else "")
                    if nm:
                        names.add(nm.lower())
    return names, virtual_tables


SQLITE_DQ = False   # --sqlite-dq：按 SQLite 双引号回退语义做静态检查(见文件头)


def check_schema_refs(sql, schema):
    """返回 (是否全部存在, 缺失项列表)。
    只做存在性检查，不做归属检查(归属需完整别名解析，留给 CODE-10)。"""
    if schema is None:
        return True, []
    missing = []
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return True, []          # 解析失败由 parse_error 处理，不在这里重复报

    alias_names, virtual = _collect_valid_names(tree)

    alias2table = {}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name in virtual:
            if t.alias:
                virtual.add(t.alias.lower())
            continue
        if name not in schema["tables"]:
            missing.append(f"table:{t.name}")
        if t.alias:
            alias2table[t.alias.lower()] = name

    for c in tree.find_all(exp.Column):
        cn = c.name.lower()
        if cn == "*" or cn in alias_names:
            continue
        tref = (c.table or "").lower()
        if tref in virtual:
            continue
        real = alias2table.get(tref, tref)
        if real and real in schema["cols"]:
            if cn not in schema["cols"][real]:
                # 关键区分:列名在库里存在(只是挂错表) vs 根本不存在。
                # 前者是 L4 归属问题，后者才是真幻觉。约束解码(L3)只能
                # 消除后者 —— 把两者混在一个指标里会低估 L3 的效果。
                kind = "wrong_table" if cn in schema["all_cols"] else "not_exist"
                missing.append(f"column[{kind}]:{c.table}.{c.name}")
        elif not real:
            # 无表限定，任一表有此列即算存在
            if cn not in schema["all_cols"]:
                if (SQLITE_DQ and isinstance(c.this, exp.Identifier)
                        and c.this.quoted and f'"{c.name}"' in sql):
                    continue      # SQLite 双引号回退：字符串字面量，交给执行判定
                missing.append(f"column[not_exist]:{c.name}")
    return (not missing), missing


def check_groupby_coverage(sql):
    """非聚合的 SELECT 列是否都在 GROUP BY 中。返回 (是否通过, 缺失列)。"""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return True, []
    for sel in [tree] + list(tree.find_all(exp.Select)):
        if not isinstance(sel, exp.Select):
            continue
        grp = sel.args.get("group")
        if not grp:
            continue
        gkeys = {e.sql(dialect="sqlite").lower() for e in grp.expressions}
        missing = []
        for item in sel.expressions:
            e = item.this if isinstance(item, exp.Alias) else item
            if e.find(exp.AggFunc) or isinstance(e, exp.Star):
                continue
            k = e.sql(dialect="sqlite").lower()
            if k not in gkeys:
                missing.append(k)
        if missing:
            return False, missing
    return True, []


# ============================================================ 执行
def _exec(cur, conn, sql, timeout_s, max_rows):
    timer = threading.Timer(timeout_s, conn.interrupt)
    timer.start()
    try:
        return cur.execute(sql).fetchmany(max_rows)
    finally:
        timer.cancel()


def run_pair(db_path, gold_sql, pred_sql, timeout_s=30.0, max_rows=50000):
    """返回 dict:gold_ok / pred_ok / multiset / ordered / gold_rows / err"""
    r = {"gold_ok": None, "pred_ok": None, "multiset": None,
         "ordered": None, "gold_rows": None, "err": ""}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        cur = conn.cursor()
    except Exception as e:
        r["err"] = f"db_open: {str(e)[:60]}"
        return r
    try:
        try:
            ga = _exec(cur, conn, gold_sql, timeout_s, max_rows)
            r["gold_ok"] = True
            r["gold_rows"] = len(ga)
        except Exception as e:
            r["gold_ok"] = False
            r["err"] = f"gold: {str(e)[:60]}"
            return r
        try:
            pb = _exec(cur, conn, pred_sql, timeout_s, max_rows)
            r["pred_ok"] = True
        except Exception as e:
            r["pred_ok"] = False
            r["err"] = f"pred: {str(e)[:80]}"
            return r
    finally:
        conn.close()
    ta = list(map(tuple, ga))
    tb = list(map(tuple, pb))
    r["multiset"] = Counter(ta) == Counter(tb)
    r["ordered"] = (ta == tb)
    return r


def gold_has_order(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite").find(exp.Order) is not None
    except Exception:
        return "order by" in sql.lower()


# ============================================================ IR 级细粒度
def _ir_clause_sets(ir):
    """把 IR 各子句摊平成可比集合,用于子句级 F1。"""
    def sig(node):
        return json.dumps(node, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"))

    def flat_cond(c, acc):
        if not isinstance(c, dict):
            return
        if c.get("cond") in ("and", "or"):
            for o in c.get("operands", []):
                flat_cond(o, acc)
        else:
            acc.add(sig(c))

    out = {"select": set(), "where": set(), "group_by": set(),
           "order_by": set(), "join_edges": set()}
    if not isinstance(ir, dict):
        return out
    for it in ir.get("select", []) or []:
        out["select"].add(sig(it.get("expr", it)))
    if ir.get("where"):
        flat_cond(ir["where"], out["where"])
    for g in ir.get("group_by", []) or []:
        out["group_by"].add(sig(g))
    for o in ir.get("order_by", []) or []:
        out["order_by"].add(sig(o))

    def walk_src(s):
        if not isinstance(s, dict):
            return
        if s.get("source") == "join":
            if s.get("on"):
                out["join_edges"].add(sig(s["on"]))
            if s.get("using"):
                out["join_edges"].add("using:" + ",".join(sorted(s["using"])))
            walk_src(s.get("left"))
            walk_src(s.get("right"))
    walk_src(ir.get("from"))
    return out


def _tree_size(node):
    if isinstance(node, dict):
        return 1 + sum(_tree_size(v) for v in node.values())
    if isinstance(node, list):
        return sum(_tree_size(v) for v in node)
    return 0


def ir_fine_grained(pred_ir, gold_ir):
    """子句级 P/R/F1 + 归一化树规模差。gold_ir 由 sql_to_ir 从 gold_sql 派生。"""
    ps, gs = _ir_clause_sets(pred_ir), _ir_clause_sets(gold_ir)
    out = {}
    for k in ps:
        p, g = ps[k], gs[k]
        if not p and not g:
            out[k] = None            # 双方都没有该子句,不计入
            continue
        inter = len(p & g)
        prec = inter / len(p) if p else 0.0
        rec = inter / len(g) if g else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[k] = {"p": prec, "r": rec, "f1": f1}
    a, b = _tree_size(pred_ir), _tree_size(gold_ir)
    out["size_ratio"] = (a / b) if b else None
    out["exact_tree"] = (json.dumps(pred_ir, sort_keys=True) ==
                         json.dumps(gold_ir, sort_keys=True))
    return out


# ============================================================ 单条评分
def _strip_fence(text, lang=""):
    """从模型输出里提取代码。

    模型常见三种输出形态:
      ① 裸内容
      ② ```sql\\n内容\\n```
      ③ 这是查询:\\n```sql\\n内容\\n```      ← 有前导解释
    ③ 若只做首尾去围栏，前导文字会残留导致解析失败。
    因此优先抓围栏**内部**的内容，抓不到再退回首尾剥离。
    """
    m = re.search(r"```(?:%s|sql|json)?\s*\n(.*?)```" % lang, text,
                  flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return re.sub(r"^\s*```(?:\w+)?\s*|\s*```\s*$", "", text,
                  flags=re.M).strip()


def score_one(rec, schemas, db_root, static_check, timeout_s):
    """返回带 category 等字段的评分结果。"""
    out = dict(rec)
    out["category"] = None
    db_id = rec.get("db_id", "")
    schema = schemas.get(db_id)
    gold_sql = rec["gold_sql"]
    pred_raw = (rec.get("pred") or "").strip()
    ptype = rec.get("pred_type", "sql")

    # ---- 1. 解析 / 编译 ----
    pred_sql = None
    if ptype == "ir":
        txt = _strip_fence(pred_raw, "json")
        try:
            ir = json.loads(txt)
        except Exception as e:
            out["category"] = "parse_error"
            out["detail"] = f"json: {str(e)[:60]}"
            return out
        out["pred_ir"] = ir
        iss = lint_ir(ir)
        if iss:
            out["category"] = "noncanonical"
            out["detail"] = repr(iss[0])
            return out
        try:
            pred_sql = compile_json(ir, strict=True)
        except (SQLCompileError, Exception) as e:
            out["category"] = "compile_error"
            out["detail"] = f"{type(e).__name__}: {str(e)[:60]}"
            return out
    else:
        pred_sql = _strip_fence(pred_raw, "sql")
        # 多条语句时只取第一条(模型偶尔会补充说明性的第二条)
        if pred_sql.count(";") >= 1:
            head = pred_sql.split(";")[0].strip()
            if head.lower().startswith(("select", "with")):
                pred_sql = head
        if not pred_sql:
            out["category"] = "parse_error"
            out["detail"] = "空输出"
            return out
        try:
            sqlglot.parse_one(pred_sql, read="sqlite")
        except Exception as e:
            out["category"] = "parse_error"
            out["detail"] = f"sql syntax: {str(e)[:60]}"
            return out
    out["pred_sql"] = pred_sql

    # ---- 2. 静态校验(B/C 组共用同一套,保证公平) ----
    ok_schema, missing = check_schema_refs(pred_sql, schema)
    out["schema_missing"] = missing
    if not ok_schema:
        # 只要有一处真幻觉就归为 col_not_exist(更严重)，否则是归属错
        out["category"] = ("col_not_exist"
                           if any("[not_exist]" in m or m.startswith("table:")
                                  for m in missing)
                           else "col_wrong_table")
        out["detail"] = ";".join(missing[:3])
        return out
    if static_check:
        ok_gb, miss_gb = check_groupby_coverage(pred_sql)
        if not ok_gb:
            out["category"] = "static_invalid"
            out["detail"] = "group_by 缺: " + ";".join(miss_gb[:3])
            return out

    # ---- 3. 执行比对 ----
    dbp = Path(db_root) / db_id / f"{db_id}.sqlite" if db_root else None
    if not dbp or not dbp.exists():
        out["category"] = "gold_broken"
        out["detail"] = f"db_missing:{db_id}"
        return out
    r = run_pair(dbp, gold_sql, pred_sql, timeout_s=timeout_s)
    out["gold_rows"] = r["gold_rows"]
    if r["gold_ok"] is not True:
        out["category"] = "gold_broken"
        out["detail"] = r["err"]
        return out
    if r["pred_ok"] is not True:
        low = r["err"].lower()
        if "no such table" in low:
            out["category"] = "col_not_exist"
        elif "no such column" in low:
            # SQLite 只说"没有这个列"，但成因有两种，必须区分:
            #   · 列名库里根本没有            → 真幻觉(L3 约束消除)
            #   · 列存在但不在 FROM 的表里     → 作用域/归属错(需 L4)
            # 未加表限定时静态检查查不出后者(它只验"库里有没有")，
            # 到执行期才暴露。不区分会把 L4 问题算成 L3 幻觉，
            # 严重低估约束解码的效果 —— 实测 D 组 46 条里有 44 条属此类。
            m = re.search(r"no such column:\s*([^\s,;)]+)", r["err"], re.I)
            col = (m.group(1) if m else "").split(".")[-1].lower()
            in_db = bool(schema) and col in schema["all_cols"]
            out["category"] = "col_wrong_table" if in_db else "col_not_exist"
            out["detail"] = r["err"] + ("  [列在库中，属作用域错]" if in_db else "")
            return out
        else:
            out["category"] = "exec_error"
        out["detail"] = r["err"]
        return out
    if not r["multiset"]:
        out["category"] = ("empty_result" if r["gold_rows"] and
                           r["gold_rows"] > 0 and r["multiset"] is False
                           and r.get("pred_ok") and False else "result_mismatch")
        out["detail"] = f"gold_rows={r['gold_rows']}"
        return out
    if gold_has_order(gold_sql) and not r["ordered"]:
        out["category"] = "order_mismatch"
        return out
    out["category"] = "ok"
    return out


# ============================================================ 汇总
def _pct(vals, p):
    if not vals:
        return 0
    vals = sorted(vals)
    return vals[min(int(len(vals) * p), len(vals) - 1)]


def aggregate(results, name=""):
    scored = [r for r in results if r["category"] != "gold_broken"]
    n = len(scored)
    broken = len(results) - n
    cats = Counter(r["category"] for r in scored)
    ok = cats["ok"]

    bar = "=" * 74
    print(f"\n{bar}\n评测报告  {name}\n{bar}")
    print(f"总样本 {len(results)}  可计分 {n}  gold 损坏跳过 {broken}")
    print(f"\n★ EX (执行等价) : {ok}/{n} = {ok/max(n,1)*100:.2f}%")

    ordered_pool = [r for r in scored
                    if r["category"] in ("ok", "order_mismatch")]
    if ordered_pool:
        o_ok = sum(1 for r in ordered_pool if r["category"] == "ok")
        print(f"  EX-ordered    : {o_ok}/{len(ordered_pool)} = "
              f"{o_ok/len(ordered_pool)*100:.2f}%  (含 ORDER BY 的子集)")

    print(f"\n误差分类:")
    for cat, desc in ERROR_TAXONOMY:
        if cat == "gold_broken":
            continue
        c = cats.get(cat, 0)
        flag = ("  ←★ L3 约束目标" if cat == "col_not_exist" else
                "  ← L4 约束目标" if cat == "col_wrong_table" else "")
        print(f"  {cat:<16}{c:>6}  ({c/max(n,1)*100:5.2f}%)  {desc}{flag}")

    # 分组
    for key, label in [("difficulty", "难度"), ("split", "域内/域外"),
                       ("dataset", "数据集")]:
        groups = defaultdict(list)
        for r in scored:
            if r.get(key):
                groups[r[key]].append(r)
        if groups:
            print(f"\n分{label}:")
            for g, arr in sorted(groups.items()):
                g_ok = sum(1 for r in arr if r["category"] == "ok")
                print(f"  {str(g):<16}{g_ok:>5}/{len(arr):<5} = "
                      f"{g_ok/len(arr)*100:6.2f}%")

    # 成本
    toks = [r["out_tokens"] for r in results if r.get("out_tokens")]
    lats = [r["latency_ms"] for r in results if r.get("latency_ms")]
    if toks or lats:
        print("\n成本:")
        if toks:
            print(f"  输出 token  中位数 {_pct(toks,.5):.0f}  p90 {_pct(toks,.9):.0f}")
        if lats:
            print(f"  延迟(ms)    P50 {_pct(lats,.5):.0f}  P95 {_pct(lats,.95):.0f}")

    # IR 级细粒度
    fg = [r["ir_fine"] for r in scored if r.get("ir_fine")]
    if fg:
        print("\nIR 级细粒度(仅 pred_type=ir):")
        for clause in ("select", "where", "group_by", "order_by", "join_edges"):
            vals = [x[clause]["f1"] for x in fg if x.get(clause)]
            if vals:
                print(f"  {clause:<12} F1 = {sum(vals)/len(vals):.4f}  (n={len(vals)})")
        et = [x["exact_tree"] for x in fg]
        print(f"  IR 树完全一致 : {sum(et)}/{len(et)} = {sum(et)/len(et)*100:.2f}%")
        sr = [x["size_ratio"] for x in fg if x.get("size_ratio")]
        if sr:
            print(f"  树规模比(pred/gold) 中位数 {_pct(sr,.5):.3f}")

    print(bar)
    return {"name": name, "n_total": len(results), "n_scored": n,
            "n_gold_broken": broken, "ex": ok / max(n, 1),
            "categories": dict(cats)}


def compare(report_paths):
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in report_paths]
    bar = "=" * 74
    print(f"\n{bar}\n多组对比\n{bar}")
    print(f"{'组':<20}{'EX':>8}{'真幻觉':>8}{'归属错':>8}"
          f"{'IR特有':>8}{'语义错':>8}")
    for r in reps:
        c = r["categories"]
        n = max(r["n_scored"], 1)
        ir_only = (c.get("parse_error", 0) + c.get("compile_error", 0)
                   + c.get("noncanonical", 0))
        print(f"{r['name']:<20}{r['ex']*100:>7.2f}%"
              f"{(c.get('col_not_exist',0)+c.get('schema_halluc',0))/n*100:>7.2f}%"
              f"{c.get('col_wrong_table',0)/n*100:>7.2f}%"
              f"{ir_only/n*100:>7.2f}%"
              f"{c.get('result_mismatch',0)/n*100:>7.2f}%")
    if len(reps) >= 2:
        print("\n关键差值:")
        d = {r["name"]: r["ex"] for r in reps}
        names = list(d)
        for i in range(1, len(names)):
            print(f"  {names[i]} − {names[i-1]} = "
                  f"{(d[names[i]]-d[names[i-1]])*100:+.2f} 点")
    print(bar)


# ============================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", help="predictions.jsonl")
    ap.add_argument("--db-root", help="数据库根目录")
    ap.add_argument("--tables", action="append", default=[], help="tables.json,可重复")
    ap.add_argument("--static-check", action="store_true",
                    help="启用 GROUP BY 覆盖等静态校验(B/C 组必开,保持一致)")
    ap.add_argument("--gold-ir", action="store_true",
                    help="从 gold_sql 派生 gold IR,计算 IR 级细粒度指标")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--sqlite-dq", action="store_true",
                    help="按 SQLite 双引号回退语义做静态检查(论文采用，见文件头)")
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default="eval_report.json")
    ap.add_argument("--compare", nargs="+", help="对比多个 report.json")
    args = ap.parse_args()
    global SQLITE_DQ
    SQLITE_DQ = args.sqlite_dq

    if args.compare:
        compare(args.compare)
        return
    if not args.pred:
        ap.error("需要 --pred 或 --compare")

    schemas = load_schemas(args.tables) if args.tables else {}
    recs = [json.loads(l) for l in Path(args.pred).open(encoding="utf-8") if l.strip()]
    print(f"载入 {len(recs)} 条预测 | schema {len(schemas)} 个库 | "
          f"静态校验 {'开' if args.static_check else '关'}"
          + (" | SQLite 双引号语义" if SQLITE_DQ else ""))

    derive = None
    if args.gold_ir:
        from sql_to_ir import sql_to_ir_ex
        derive = sql_to_ir_ex

    results = []
    for i, rec in enumerate(recs):
        r = score_one(rec, schemas, args.db_root, args.static_check, args.timeout)
        if derive and r.get("pred_ir") is not None:
            try:
                gold_ir, _, _ = derive(rec["gold_sql"])
                r["ir_fine"] = ir_fine_grained(r["pred_ir"], gold_ir)
            except Exception:
                pass
        r.pop("pred_ir", None)
        results.append(r)
        if (i + 1) % 200 == 0:
            print(f"  [{i+1}/{len(recs)}]", flush=True)

    summary = aggregate(results, args.name or Path(args.pred).stem)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    detail = Path(args.out).with_suffix(".detail.json")
    detail.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    print(f"汇总: {args.out}\n明细: {detail}")


if __name__ == "__main__":
    main()
