"""
SQL 转译基线 (transpile_baseline.py)
====================================

回应"为什么不直接生成 SQLite SQL、再用现成转译器换方言"这一质疑。
在全部 gold 查询上并列比较两条方言路线:

  IR 路线 : gold IR --compiler.py--> 目标方言 SQL        (论文表 7 的做法)
  转译路线: gold SQLite SQL --sqlglot.transpile--> 目标方言 SQL

度量分三层:
  ① 成功率      : 编译/转译不抛异常;另记 sqlglot 以 RAISE 级别自报"不支持"的条数
  ② 可解析率    : 输出能被 sqlglot 按目标方言解析(与 verify_dialects.py 口径一致)。
                  这是宽松判据,不等于数据库能接受,更不等于语义正确。
  ③ 构造级检查  : 针对 SQLite 与目标方言语义不同、且规则明确的构造,对两条路线的输出逐条检查。
       确定错误(输出不合法,或合法但结果必然不同):
         bool_value     布尔谓词出现在 SUM/AVG/算术/CAST 中      (PG、SQL Server 不合法)
         nonbool_cond   非布尔表达式直接作 WHERE/ON/CASE 条件      (PG、SQL Server 不合法)
         fetch_no_order OFFSET…FETCH 所在查询没有 ORDER BY       (SQL Server 不合法)
         order_in_sub   子查询/CTE 中有 ORDER BY 但无分页         (SQL Server 不合法)
         sqlite_func    目标方言不存在的函数名(如 PG 的 INSTR)
         time_format    日期格式串未按目标方言翻译(PG/SQL Server 仍含 %;MySQL 含 %M %J %s 等)
         cast_type      CAST 目标类型在 MySQL 中不合法(INTEGER、TEXT 等)
         pipe_concat    || 拼接                                   (MySQL 为逻辑或;SQL Server 2022 及以前不支持)
         in_limit       IN 子查询直接带 LIMIT                      (MySQL 不支持)
         agg_arity      STRING_AGG 缺少分隔符参数                  (SQL Server 不合法)
       语义风险(不报错,但在部分数据上结果不同):
         single_float   CAST 到单精度浮点(PG/SQL Server 的 REAL,MySQL 的 FLOAT);SQLite 的 REAL 为双精度
         like_case      PG 的 LIKE 区分大小写,SQLite 不区分
         div_zero       除数为 0 时 PG/SQL Server 报错,SQLite 返回 NULL(未用 NULLIF 保护的非常量除数)
         length_bytes   MySQL 的 LENGTH 按字节计数,SQLite 按字符计数
       两条路线共有(源于 gold 本身,两条路线都不处理):
         dq_string      双引号包裹的字符串值被当成标识符(Spider 语料)
         groupby_bare   SELECT 中的非聚合列不在 GROUP BY 中     (PG/SQL Server 报错;启发式,PG 按主键分组时可放行)

用法:
  python transpile_baseline.py cov_*_l4.json \\
      --tables bird/dev_tables.json --tables bird/train_tables.json \\
      --tables spider/tables.json --out transpile_report.json
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sqlglot                                          # noqa: E402
from sqlglot import exp                                 # noqa: E402
from sqlglot.errors import ErrorLevel                   # noqa: E402
from compiler import compile_json                       # noqa: E402

# 本项目方言名 -> sqlglot 方言名
TARGETS = {"mysql": "mysql", "postgres": "postgres", "mssql": "tsql"}
ROUTES = ("ir", "tr")
ROUTE_NAME = {"ir": "IR 编译", "tr": "sqlglot 转译"}

ROUTE_CHECKS = ("bool_value", "nonbool_cond", "fetch_no_order", "order_in_sub",
                "sqlite_func", "time_format", "cast_type", "pipe_concat", "in_limit",
                "agg_arity")
RISK_CHECKS = ("single_float", "like_case", "div_zero", "length_bytes")
SHARED_CHECKS = ("dq_string", "groupby_bare")
# MySQL DATE_FORMAT 中与 SQLite strftime 含义不同的格式码
MYSQL_BAD_FMT = re.compile(r"%[MJsfWu]")

# 目标方言中不存在的函数名(只收规则明确的)
BAD_FUNCS = {
    "mysql": ["STRFTIME", "JULIANDAY", "DATETIME", "IIF", "TOTAL", "CHARINDEX",
              "TO_CHAR", "STRPOS"],
    "postgres": ["INSTR", "STRFTIME", "JULIANDAY", "DATETIME", "IIF", "TOTAL",
                 "GROUP_CONCAT", "CHARINDEX", "LOCATE", "DATE_FORMAT", "TO_DAYS",
                 "DATEDIFF"],
    "mssql": ["INSTR", "STRFTIME", "JULIANDAY", "DATETIME", "SUBSTR", "LENGTH",
              "TOTAL", "GROUP_CONCAT", "LOCATE", "DATE_FORMAT", "TO_CHAR", "STRPOS",
              "TO_DAYS", "DATE", "NOW"],
}
# MySQL CAST 不接受的目标类型
MYSQL_BAD_CAST = {"INT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "TEXT",
                  "VARCHAR", "BOOLEAN", "BOOL"}

PRED = (exp.Predicate, exp.Connector, exp.Not)


# ---------------------------------------------------------------- 文本工具
_LIT = re.compile(r"'(?:[^']|'')*'")


def strip_literals(sql):
    return _LIT.sub("''", sql)


def call_spans(text, name):
    """返回 text 中所有 name( ... ) 调用的括号内文本(按括号配对,跳过字符串)。"""
    out = []
    for m in re.finditer(r"\b%s\s*\(" % name, text, flags=re.I):
        i, depth, j, in_str = m.end(), 1, m.end(), False
        while j < len(text) and depth:
            ch = text[j]
            if in_str:
                if ch == "'":
                    if j + 1 < len(text) and text[j + 1] == "'":
                        j += 1
                    else:
                        in_str = False
            elif ch == "'":
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        out.append(text[i:j - 1])
    return out


def cast_types(text):
    """CAST(x AS T) 中的 T(大写)。按最后一个顶层 AS 切分。"""
    types = []
    for inner in call_spans(strip_literals(text), "CAST"):
        depth, last = 0, -1
        up = inner.upper()
        for k, ch in enumerate(up):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0 and up.startswith(" AS ", k):
                last = k
        if last >= 0:
            types.append(up[last + 4:].strip())
    return types


def unparen(e):
    while isinstance(e, exp.Paren):
        e = e.this
    return e


# ---------------------------------------------------------------- 构造级检查
def bad_cond(e):
    e = unparen(e)
    if isinstance(e, (exp.And, exp.Or)):
        return bad_cond(e.this) or bad_cond(e.expression)
    if isinstance(e, exp.Not):
        return bad_cond(e.this)
    return not isinstance(e, (exp.Predicate, exp.Boolean))


def top_level_commas(inner):
    depth, n, in_str = 0, 0, False
    for ch in inner:
        if in_str:
            in_str = ch != "'"
        elif ch == "'":
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            n += 1
    return n


def paged(node):
    return (node.args.get("offset") is not None
            or node.args.get("limit") is not None)


def check_output(sql, d, tree):
    """对一条目标方言输出做构造级检查,返回命中的检查名集合(确定错误与语义风险)。"""
    hits = set()
    flat = strip_literals(sql)
    up = flat.upper()

    if d in ("postgres", "mssql") and tree is not None:
        ctx = [exp.Sum, exp.Avg, exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Cast]
        if d == "mssql":
            ctx += [exp.Count, exp.Min, exp.Max]
        for node in tree.find_all(*ctx):
            args = [node.this]
            if isinstance(node, exp.Binary):
                args.append(node.expression)
            if any(a is not None and isinstance(unparen(a), PRED) for a in args):
                hits.add("bool_value")
                break
        conds = [w.this for w in tree.find_all(exp.Where, exp.Having)]
        conds += [j.args["on"] for j in tree.find_all(exp.Join) if j.args.get("on")]
        for case in tree.find_all(exp.Case):
            if case.args.get("this") is not None:     # 简单 CASE:WHEN 后是取值,不是条件
                continue
            conds += [i.this for i in case.args.get("ifs") or []]
        if any(c is not None and bad_cond(c) for c in conds):
            hits.add("nonbool_cond")
        for div in tree.find_all(exp.Div):
            r = unparen(div.expression)
            if isinstance(r, exp.Nullif):
                continue
            if isinstance(r, exp.Literal) and r.is_number:
                try:
                    if float(r.this) != 0:
                        continue
                except ValueError:
                    pass
            hits.add("div_zero")
            break

    if d == "mssql" and tree is not None:
        for node in tree.find_all(exp.Select, exp.SetOperation):
            is_fetch = node.args.get("offset") is not None or isinstance(
                node.args.get("limit"), exp.Fetch)
            if not is_fetch:
                continue
            has_order = node.args.get("order") is not None
            if isinstance(node, exp.SetOperation):
                last = node.expression
                has_order = has_order or (isinstance(last, exp.Select)
                                          and last.args.get("order") is not None)
            if not has_order:
                hits.add("fetch_no_order")
                break
        inners = [x.this for x in tree.find_all(exp.Subquery)]
        inners += [c.this for c in tree.find_all(exp.CTE)]
        inners += [n.args["query"] for n in tree.find_all(exp.In)
                   if isinstance(n.args.get("query"), (exp.Select, exp.SetOperation))]
        for q in inners:
            if isinstance(q, (exp.Select, exp.SetOperation)) and \
                    q.args.get("order") is not None and not paged(q):
                hits.add("order_in_sub")
                break
        if any(top_level_commas(inner) == 0 for inner in call_spans(sql, "STRING_AGG")):
            hits.add("agg_arity")

    for fn in BAD_FUNCS[d]:
        if re.search(r"\b%s\s*\(" % fn, up):
            hits.add("sqlite_func")
            break

    if d in ("postgres", "mssql"):
        fname = "TO_CHAR" if d == "postgres" else "FORMAT"
        if any("%" in inner for inner in call_spans(sql, fname)):
            hits.add("time_format")
    else:
        for inner in call_spans(sql, "DATE_FORMAT"):
            if any(MYSQL_BAD_FMT.search(lit) for lit in _LIT.findall(inner)):
                hits.add("time_format")
                break

    types = cast_types(sql)
    if d == "mysql":
        if any(re.split(r"[\s(]", t)[0] in MYSQL_BAD_CAST for t in types):
            hits.add("cast_type")
        if any(re.split(r"[\s(]", t)[0] == "FLOAT" and "(" not in t for t in types):
            hits.add("single_float")
        if re.search(r"\bLENGTH\s*\(", up):
            hits.add("length_bytes")
        if tree is not None:
            for node in tree.find_all(exp.In):
                q = node.args.get("query")
                if isinstance(q, exp.Subquery):
                    q = q.this
                if isinstance(q, (exp.Select, exp.SetOperation)) and paged(q):
                    hits.add("in_limit")
                    break
    else:
        if any(re.split(r"[\s(]", t)[0] in ("REAL", "FLOAT4") for t in types):
            hits.add("single_float")

    if d == "postgres" and tree is not None and tree.find(exp.Like) is not None:
        hits.add("like_case")

    if d in ("mysql", "mssql") and "||" in flat:
        hits.add("pipe_concat")
    return hits


def shared_checks(rec, ir, schema_cols, d):
    """两条路线共有、源于 gold 本身的问题。"""
    hits = set()
    cols = schema_cols.get(rec.get("db_id"))
    if cols is not None:
        found = []

        def visit(n):
            if isinstance(n, dict):
                if (n.get("expr") == "column" and n.get("quoted")
                        and not n.get("table")
                        and str(n.get("name", "")).lower() not in cols):
                    found.append(n)
                for v in n.values():
                    visit(v)
            elif isinstance(n, list):
                for v in n:
                    visit(v)
        visit(ir)
        if found:
            hits.add("dq_string")
    if d in ("postgres", "mssql") and not groupby_ok(rec.get("sql") or ""):
        hits.add("groupby_bare")
    return hits


def groupby_ok(sql):
    """非聚合的 SELECT 列是否都在 GROUP BY 中(与 eval_harness 的静态校验同法)。"""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return True
    for sel in tree.find_all(exp.Select):
        grp = sel.args.get("group")
        if not grp:
            continue
        keys = {e.sql(dialect="sqlite").lower() for e in grp.expressions}
        for item in sel.expressions:
            e = item.this if isinstance(item, exp.Alias) else item
            if e.find(exp.AggFunc) or isinstance(e, exp.Star):
                continue
            if e.sql(dialect="sqlite").lower() not in keys:
                return False
    return True


# ---------------------------------------------------------------- 主流程
def load_schema_cols(paths):
    out = {}
    for p in paths:
        for db in json.loads(Path(p).read_text(encoding="utf-8")):
            cols = {str(c).lower() for _, c in db.get("column_names_original", [])
                    if c and c != "*"}
            out[db["db_id"]] = cols
    return out


def parse_or_none(sql, sg):
    try:
        return sqlglot.parse_one(sql, read=sg)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="cov_*_l4.json(含 sql 与 ir 字段)")
    ap.add_argument("--tables", action="append", default=[],
                    help="tables.json,可重复;用于识别双引号伪列")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--out", default="transpile_report.json")
    args = ap.parse_args()

    schema_cols = load_schema_cols(args.tables)
    recs = []
    for f in args.files:
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            if r.get("ir"):
                recs.append((Path(f).stem, r))
    if args.limit:
        recs = recs[:args.limit]
    n = len(recs)

    ok = {rt: Counter() for rt in ROUTES}
    parse_ok = {rt: Counter() for rt in ROUTES}
    rewritten = {rt: Counter() for rt in ROUTES}
    unsupported = Counter()
    checks = {rt: defaultdict(Counter) for rt in ROUTES}
    shared = defaultdict(Counter)
    any_err = {rt: Counter() for rt in ROUTES}
    any_risk = {rt: Counter() for rt in ROUTES}
    both = defaultdict(Counter)            # d -> {"only_ir","only_tr","both","neither"}
    examples = defaultdict(list)
    fail_reason = {rt: defaultdict(Counter) for rt in ROUTES}

    for i, (src, r) in enumerate(recs):
        ir, gold = r["ir"], r.get("sql") or ""
        try:
            base_ir = compile_json(ir, "sqlite", strict=True)
        except Exception:
            base_ir = None
        try:
            base_tr = sqlglot.transpile(gold, read="sqlite", write="sqlite")[0]
        except Exception:
            base_tr = None
        for d, sg in TARGETS.items():
            outs = {}
            try:
                outs["ir"] = compile_json(ir, d, strict=True)
            except Exception as e:
                fail_reason["ir"][d][f"{type(e).__name__}: {str(e)[:50]}"] += 1
            try:
                outs["tr"] = sqlglot.transpile(gold, read="sqlite", write=sg)[0]
            except Exception as e:
                fail_reason["tr"][d][f"{type(e).__name__}: {str(e)[:50]}"] += 1
            try:
                sqlglot.transpile(gold, read="sqlite", write=sg,
                                  unsupported_level=ErrorLevel.RAISE)
            except Exception:
                unsupported[d] += 1

            err, trees = {}, {}
            for rt in ROUTES:
                if rt not in outs:
                    err[rt] = True
                    continue
                sql = outs[rt]
                ok[rt][d] += 1
                base = base_ir if rt == "ir" else base_tr
                if base is not None and sql != base:
                    rewritten[rt][d] += 1
                tree = trees[rt] = parse_or_none(sql, sg)
                if tree is not None:
                    parse_ok[rt][d] += 1
                hits = check_output(sql, d, tree)
                for h in hits:
                    checks[rt][h][d] += 1
                    if len(examples[(rt, h, d)]) < args.examples:
                        examples[(rt, h, d)].append(
                            {"gold": gold[:200], "out": sql.replace("\n", " ")[:260]})
                route_err = bool(hits & set(ROUTE_CHECKS)) or tree is None
                err[rt] = route_err
                if route_err:
                    any_err[rt][d] += 1
                if hits & set(RISK_CHECKS):
                    any_risk[rt][d] += 1
            for h in shared_checks(r, ir, schema_cols, d):
                shared[h][d] += 1
            key = ("both" if err["ir"] and err["tr"] else
                   "only_ir" if err["ir"] else
                   "only_tr" if err["tr"] else "neither")
            both[d][key] += 1
        if (i + 1) % 2000 == 0:
            print(f"  [{i + 1}/{n}]", flush=True)

    # ------------------------------------------------------------ 打印
    bar = "=" * 78
    pct = lambda c: f"{c}/{n} ({c / n * 100:.2f}%)"
    print(f"{bar}\nIR 编译 vs sqlglot 转译  (N={n}, sqlglot {sqlglot.__version__})\n{bar}")
    for d in TARGETS:
        print(f"\n[{d}]")
        for rt in ROUTES:
            print(f"  {ROUTE_NAME[rt]:<12} 成功 {pct(ok[rt][d]):<22} 可解析 "
                  f"{pct(parse_ok[rt][d]):<22} 需改写 {rewritten[rt][d] / n * 100:.1f}%")
        print(f"  sqlglot 自报不支持(RAISE): {pct(unsupported[d])}")
        print(f"  {'检查项':<16}{'IR 编译':>14}{'sqlglot 转译':>16}")
        for h in ROUTE_CHECKS + RISK_CHECKS:
            a, b = checks["ir"][h][d], checks["tr"][h][d]
            if a or b:
                print(f"  {h:<16}{a:>14}{b:>16}")
        print(f"  {'确定错误(并集)':<12}{any_err['ir'][d]:>14}{any_err['tr'][d]:>16}")
        print(f"  {'语义风险(并集)':<12}{any_risk['ir'][d]:>14}{any_risk['tr'][d]:>16}")
        print(f"  分布: {dict(both[d])}")
        sh = {h: shared[h][d] for h in SHARED_CHECKS if shared[h][d]}
        print(f"  两条路线共有: {sh}")

    rep = {"n": n, "sqlglot": sqlglot.__version__,
           "success": {rt: dict(ok[rt]) for rt in ROUTES},
           "parse_ok": {rt: dict(parse_ok[rt]) for rt in ROUTES},
           "rewritten_vs_sqlite": {rt: dict(rewritten[rt]) for rt in ROUTES},
           "sqlglot_unsupported_raise": dict(unsupported),
           "route_checks": {rt: {h: dict(c) for h, c in checks[rt].items()} for rt in ROUTES},
           "definite_error_union": {rt: dict(any_err[rt]) for rt in ROUTES},
           "risk_union": {rt: dict(any_risk[rt]) for rt in ROUTES},
           "error_overlap": {d: dict(c) for d, c in both.items()},
           "shared_checks": {h: dict(c) for h, c in shared.items()},
           "failures": {rt: {d: dict(c) for d, c in fail_reason[rt].items()} for rt in ROUTES},
           "examples": {f"{rt}|{h}|{d}": v for (rt, h, d), v in examples.items()}}
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n报告已写入: {args.out}")


if __name__ == "__main__":
    main()
