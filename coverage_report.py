"""
JSON-IR 覆盖率评测脚本  (v2, 并发)
====================================

相对 v1 的关键变化 —— 都是为了把"100%"变成经得起审稿的数字:

  [NEW-1] 严格编译 (strict=True)。IR 里只要有一个 raw 节点就报错，
          "零逃生舱"从统计口径变成形式化保证。同时保留非严格编译做对照。
  [NEW-2] 序敏感执行等价。v1 只用 Counter 做多重集比较，ORDER BY 完全不参与
          验证 —— NULLS 修饰符丢失、排序方向错误这类问题原理上就测不出来。
          v2 对含 ORDER BY 的 gold 额外做 list 比较。
  [NEW-3] AST 往返一致性。执行等价是弱测试（单实例、单数据库），
          AST 对比才是强测试。带三条规范化规则消除无害差异。
  [NEW-4] 弱测试占比统计。gold 返回 0 行 / 1 行的样本，"通过"几乎不含信息量，
          必须单独报出来。
  [NEW-5] 不再截断 SQL（--truncate 可恢复），否则事后无法补做 AST 对比。
  [NEW-6] --dedup-sql 按 gold SQL 去重，报"覆盖了多少种模式"而非"多少条样本"。
  [NEW-7] notes（未知函数名等）单独汇总，用于闭集/约束解码论证。

用法:
  python coverage_report.py --data bird/dev.json      --db-root bird/dev_databases
  python coverage_report.py --data bird/train/train.json --db-root bird/train_databases --workers 8
  python coverage_report.py --data spider/train_spider.json --db-root spider/database --dedup-sql
  python coverage_report.py --demo

五级验证:
  ① parse → ② convert(FULL/PARTIAL) → ③ strict compile + 语法回验
  → ④ AST 往返一致 → ⑤ 执行等价(多重集 + 序敏感)
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).parent))
from sql_to_ir import (sql_to_ir_ex, sqlite_dq_string_names,   # noqa: E402
                       is_sqlite_dq_string, quoted_ident_names)
from compiler import compile_json, RawNotAllowed          # noqa: E402


# ============================================================ 数据加载
def load_dataset(path: Path):
    """兼容 BIRD(SQL字段) 与 Spider(query字段)。返回 [(id, db_id, sql, question)]"""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for i, row in enumerate(data):
        sql = row.get("SQL") or row.get("query") or row.get("sql")
        if not sql:
            continue
        items.append((row.get("question_id", i), row.get("db_id", ""),
                      sql, row.get("question", "")))
    return items


# ============================================================ AST 规范化对比
def _normalize_ast(tree: exp.Expression, dq_strings=None) -> exp.Expression:
    """消除与语义无关、但会造成 AST 字面差异的噪声。
    两侧对称施加，因此不会掩盖真实差异。每一条都必须是保语义的。

    第零趟(仅当传入 dq_strings，即调用方给了 schema):
      ⑫ SQLite 双引号回退  —— `= "France"`(库中无此列、也非别名) ≡ `= 'France'`。
                            [FIX-17] 转换器按同一规则把它转成字面量；不加这条，
                            gold 侧仍被 sqlglot 解析为列，往返必然不一致。
                            判定见 sql_to_ir.sqlite_dq_string_names，两侧各按
                            自己的原文计算；另一侧以反引号/方括号写出的同名
                            标识符视为列(tables.json 漏列时防误判)。

    ⚠️ 必须分两趟。sqlglot 的 transform 自顶向下遍历，**替换节点时新节点的
    子树不会再被访问**。规则④把 IIF 改写成新构造的 Case，若与词法归一化
    放在同一趟，Case 内部的列限定符就逃过了剥离 —— 实测 BIRD dev 上
    22 条 gold(全部含 IIF)因此误报为 AST 不一致。

    第一趟(结构改写，会替换节点):
      ④ IIF → CASE       —— 转换器把 IIF 统一降解为 CASE
      ⑥ 简单 CASE 展开    —— `CASE x WHEN v` ≡ `CASE WHEN x = v`
      ⑪ NOT LIKE 形态     —— `b NOT LIKE 'x'` ≡ `NOT (b LIKE 'x')`

    第二趟(词法归一化，只改属性不换节点):
      ② ORDER BY 方向     —— "ORDER BY 2" 与 "ORDER BY 2 ASC" 统一
      ③ NULLS 修饰符      —— 补齐为方言默认(SQLite: ASC→FIRST, DESC→LAST)
      ⑤ JOIN 关键字       —— `JOIN` ≡ `INNER JOIN`，`LEFT OUTER` ≡ `LEFT`
      ⑦ 布尔字面量        —— SQLite 无原生布尔，`TRUE`/`FALSE` ≡ `1`/`0`
      ⑧ 数值格式          —— `1000.00` ≡ `1000.0` ≡ `1000`
      ⑨ 标识符引号        —— `cast` ≡ `"cast"`
      ⑩ 列限定符+表别名    —— `School` ≡ `schools.School`。[L4] IR 要求每个
                            列引用带真实表名，编译时补出限定符。剥列限定符
                            必须同时剥表别名，否则产生悬空别名导致误报。

    第三趟: 冗余括号迭代剥离到不动点。
    """

    def _structural(node):
        # ⑪ NOT LIKE → NOT(LIKE)
        if isinstance(node, exp.Like) and node.args.get("negate"):
            node.set("negate", None)
            return exp.Not(this=node)
        # ④ 独立的 IIF 函数调用 → CASE(CASE 的 WHEN 分支在 sqlglot 里也是 If)
        if isinstance(node, exp.If) and not isinstance(node.parent, exp.Case):
            return exp.Case(ifs=[exp.If(this=node.this, true=node.args["true"])],
                            default=node.args.get("false"))
        # ⑥ 简单 CASE → searched CASE
        if isinstance(node, exp.Case) and node.args.get("this") is not None:
            operand = node.args["this"]
            return exp.Case(
                ifs=[exp.If(this=exp.EQ(this=operand.copy(), expression=i.this),
                            true=i.args["true"])
                     for i in node.args.get("ifs", [])],
                default=node.args.get("default"))
        return node

    def _lexical(node):
        if isinstance(node, exp.Ordered):                          # ② ③
            node.set("desc", bool(node.args.get("desc")))
            nf = node.args.get("nulls_first")
            if nf is None:
                nf = not node.args.get("desc")
            node.set("nulls_first", bool(nf))
        if isinstance(node, exp.Join):                             # ⑤
            side = str(node.args.get("side") or "").upper()
            kind = str(node.args.get("kind") or "").upper()
            if side in ("LEFT", "RIGHT", "FULL") or kind in ("", "INNER"):
                node.set("kind", None)
        if isinstance(node, exp.Boolean):                          # ⑦
            return exp.Literal.number(1 if node.this else 0)
        if isinstance(node, exp.Literal) and not node.args.get("is_string"):  # ⑧
            txt = str(node.this)
            try:
                v = float(txt)
                return exp.Literal.number(
                    str(int(v)) if v == int(v) and "e" not in txt.lower()
                    else repr(v))
            except (ValueError, OverflowError):
                return node
        if isinstance(node, exp.Identifier):                       # ⑨
            node.set("quoted", False)
        if isinstance(node, exp.Column):                           # ⑩
            node.set("table", None)
        if isinstance(node, exp.Table):                            # ⑩
            node.set("alias", None)
        return node

    if dq_strings:                                                 # ⑫
        tree = tree.transform(
            lambda n: (exp.Literal.string(n.name)
                       if is_sqlite_dq_string(n, dq_strings) else n),
            copy=True)
    out = tree.transform(_structural, copy=True)
    # 结构改写可能嵌套(IIF 里套 IIF)，跑到不动点
    for _ in range(8):
        nxt = out.transform(_structural, copy=True)
        if nxt.sql() == out.sql():
            out = nxt
            break
        out = nxt
    out = out.transform(_lexical, copy=True)
    # 冗余括号剥离同样需要迭代:用子节点替换父节点时会丢失已应用的替换
    for _ in range(16):
        if out.find(exp.Paren) is None:
            break
        out = out.transform(lambda n: n.this if isinstance(n, exp.Paren) else n,
                            copy=True)
    return out


def ast_equivalent(sql_a: str, sql_b: str, dialect: str = "sqlite", schema=None):
    """返回 (bool|None, canon_a, canon_b)。解析失败返回 None。
    schema({表名小写: [列名小写]})传入时启用规则⑫(SQLite 双引号回退)；
    不传时与 v4 逐字一致(eval_harness 等旧调用不受影响)。"""
    try:
        ta = sqlglot.parse_one(sql_a, read=dialect)
        tb = sqlglot.parse_one(sql_b, read=dialect)
        dqa = dqb = set()
        if schema and dialect == "sqlite":
            # 一侧以反引号/方括号写出的名字必是标识符，另一侧同名也不按字符串处理
            oa = quoted_ident_names(sql_a, dialect)[1]
            ob = quoted_ident_names(sql_b, dialect)[1]
            dqa = sqlite_dq_string_names(sql_a, ta, schema, dialect, extra_known=ob)
            dqb = sqlite_dq_string_names(sql_b, tb, schema, dialect, extra_known=oa)
        a = _normalize_ast(ta, dqa)
        b = _normalize_ast(tb, dqb)
    except Exception:
        return None, "", ""
    ca = a.sql(dialect=dialect, normalize=True, comments=False).lower()
    cb = b.sql(dialect=dialect, normalize=True, comments=False).lower()
    return ca == cb, ca, cb


# ============================================================ 带超时的执行
def _exec_with_timeout(cur, conn, sql: str, timeout_s: float, max_rows: int):
    """用 sqlite3 的 interrupt 机制实现单条查询超时。"""
    timer = threading.Timer(timeout_s, conn.interrupt)
    timer.start()
    try:
        return cur.execute(sql).fetchmany(max_rows)
    finally:
        timer.cancel()


def exec_equivalent(db_path: Path, sql_a: str, sql_b: str, gold_has_order: bool,
                    timeout_s: float = 60.0, max_rows: int = 50000):
    """在 SQLite 上执行两条 SQL。返回 dict:
        multiset : bool|None  多重集等价（v1 的口径）
        ordered  : bool|None  序敏感等价（仅 gold 含 ORDER BY 时有意义）
        rows     : int|None   gold 返回行数（用于弱测试统计）
        note     : str
    错误归因: gold 报错→跳过(数据集脏样本); generated 报错→判不等价(必须暴露)。
    """
    out = {"multiset": None, "ordered": None, "rows": None, "note": ""}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        cur = conn.cursor()
    except Exception as e:
        out["note"] = f"exec_error: {str(e)[:80]}"
        return out
    try:
        try:
            ra = _exec_with_timeout(cur, conn, sql_a, timeout_s, max_rows)
        except Exception as e:
            msg = str(e)
            out["note"] = (f"gold_timeout(>{timeout_s}s)" if "interrupt" in msg.lower()
                           else f"gold_error: {msg[:80]}")
            return out
        try:
            rb = _exec_with_timeout(cur, conn, sql_b, timeout_s, max_rows)
        except Exception as e:
            msg = str(e)
            if "interrupt" in msg.lower():
                out["note"] = f"generated_timeout(>{timeout_s}s)"
                return out
            # gold 跑通但生成SQL报错 = 我们的问题, 判不等价以暴露为 FAIL
            out["multiset"] = False
            out["note"] = f"generated_error: {msg[:80]}"
            return out
    finally:
        conn.close()

    ta, tb = list(map(tuple, ra)), list(map(tuple, rb))
    out["rows"] = len(ta)
    out["multiset"] = Counter(ta) == Counter(tb)
    # [NEW-2] 只有 gold 明确写了 ORDER BY，行序才具有语义
    out["ordered"] = (ta == tb) if gold_has_order else None
    out["note"] = f"rows={len(ta)}/{len(tb)}"
    if len(ta) >= max_rows:
        out["note"] += f" (截断于{max_rows})"
    return out


def _has_order_by(sql: str) -> bool:
    try:
        return sqlglot.parse_one(sql, read="sqlite").find(exp.Order) is not None
    except Exception:
        return "order by" in sql.lower()


# ============================================================ 单条评测
def evaluate_one(task):
    """task = (seq, qid, db_id, sql, question, db_path_str|None, sql_timeout, truncate)
    worker 进程内部自建 sqlite 连接(连接不可跨进程)。"""
    (seq, qid, db_id, sql, question, db_path_str, sql_timeout, truncate,
     schema, sqlite_dq) = task
    cut = (lambda s: s[:200]) if truncate else (lambda s: s)
    rec = {"seq": seq, "id": qid, "db_id": db_id, "sql": cut(sql),
           "question": question, "stage": None, "class": None,
           "raw_events": [], "notes": [], "error": None,
           "exec_match": None, "exec_ordered": None, "ast_match": None,
           "strict_ok": None, "rows": None}

    # ① parse + ② convert
    try:
        ir, raw_events, notes = sql_to_ir_ex(sql, schema=schema,
                                             sqlite_dq=sqlite_dq)
        rec["raw_events"], rec["notes"], rec["ir"] = raw_events, notes, ir
    except Exception as e:
        rec.update(stage="convert", **{"class": "FAIL"})
        rec["error"] = f"{type(e).__name__}: {str(e)[:150]}"
        return rec

    clean_ir = {k: v for k, v in ir.items() if not k.startswith("_")}

    # ③ 严格编译（零 raw 的形式化验证）
    try:
        gen_sql = compile_json(clean_ir, strict=True)
        rec["strict_ok"] = True
    except RawNotAllowed as e:
        rec["strict_ok"] = False
        rec["error"] = str(e)[:150]
        try:                       # 退回非严格模式继续后面的验证
            gen_sql = compile_json(clean_ir, strict=False)
        except Exception as e2:
            rec.update(stage="compile", **{"class": "FAIL"})
            rec["error"] = f"{type(e2).__name__}: {str(e2)[:150]}"
            return rec
    except Exception as e:
        rec.update(stage="compile", **{"class": "FAIL"})
        rec["error"] = f"{type(e).__name__}: {str(e)[:150]}"
        return rec

    rec["gen_sql"] = cut(gen_sql)

    # 语法回验
    try:
        sqlglot.parse_one(gen_sql, read="sqlite")
    except Exception as e:
        rec.update(stage="syntax", **{"class": "FAIL"})
        rec["error"] = f"生成SQL语法错误: {str(e)[:120]}"
        return rec

    # ④ AST 往返一致
    ok, ca, cb = ast_equivalent(sql, gen_sql,
                                schema=schema if sqlite_dq else None)
    rec["ast_match"] = ok
    if ok is False:
        rec["ast_gold"] = cut(ca)
        rec["ast_gen"] = cut(cb)

    # ⑤ 执行等价
    if db_path_str:
        db_path = Path(db_path_str)
        if db_path.exists():
            r = exec_equivalent(db_path, sql, gen_sql, _has_order_by(sql),
                                timeout_s=sql_timeout)
            rec["exec_match"] = r["multiset"]
            rec["exec_ordered"] = r["ordered"]
            rec["rows"] = r["rows"]
            rec["exec_note"] = r["note"]
            if r["multiset"] is False or r["ordered"] is False:
                rec.update(stage="execute", **{"class": "FAIL"})
                rec["error"] = (r["note"] if r["note"].startswith("generated")
                                else ("roundtrip 行序不一致" if r["multiset"]
                                      else "roundtrip 结果集不一致"))
                return rec
        else:
            rec["exec_note"] = f"db_missing: {db_path.name}"

    rec["stage"] = "done"
    rec["class"] = "FULL" if not raw_events else "PARTIAL"
    return rec


# ============================================================ 进度日志
class Progress:
    def __init__(self, total: int, log_every: int = 25):
        self.total, self.log_every = total, log_every
        self.done = 0
        self.cnt = Counter()
        self.t0 = time.time()

    def update(self, rec):
        self.done += 1
        self.cnt[rec["class"]] += 1
        if rec["class"] == "FAIL":
            print(f"  ✗ FAIL id={rec['id']} db={rec['db_id']} "
                  f"stage={rec['stage']} | {rec['error']}", flush=True)
        elif rec.get("ast_match") is False:
            print(f"  ~ AST≠ id={rec['id']} db={rec['db_id']}", flush=True)
        if self.done % self.log_every == 0 or self.done == self.total:
            el = time.time() - self.t0
            rate = self.done / el if el > 0 else 0
            eta = (self.total - self.done) / rate if rate > 0 else 0
            print(f"[{self.done:5d}/{self.total}] FULL={self.cnt['FULL']} "
                  f"PARTIAL={self.cnt['PARTIAL']} FAIL={self.cnt['FAIL']} | "
                  f"{rate:5.1f} 条/秒 | ETA {eta/60:4.1f} 分钟", flush=True)


# ============================================================ 汇总
def summarize(records, title=""):
    n = len(records)
    if n == 0:
        print("没有可评测的样本")
        return
    cnt = Counter(r["class"] for r in records)
    full, partial, fail = cnt.get("FULL", 0), cnt.get("PARTIAL", 0), cnt.get("FAIL", 0)
    bar = "=" * 68
    print(f"\n{bar}\n覆盖率报告 {title}\n{bar}")
    print(f"总样本数                : {n}")
    print(f"FULL    完全结构化      : {full:6d}  ({full/n*100:6.2f}%)")
    print(f"PARTIAL 含raw逃生舱     : {partial:6d}  ({partial/n*100:6.2f}%)")
    print(f"FAIL    失败            : {fail:6d}  ({fail/n*100:6.2f}%)")
    print(f"可用覆盖率(FULL+PARTIAL): {(full+partial)/n*100:.2f}%")

    strict = [r for r in records if r.get("strict_ok") is not None]
    if strict:
        ok = sum(1 for r in strict if r["strict_ok"])
        print(f"\n[严格编译] 零 raw 通过   : {ok}/{len(strict)} "
              f"({ok/len(strict)*100:.2f}%)   ← 形式化保证，非统计口径")

    astd = [r for r in records if r.get("ast_match") is not None]
    if astd:
        ok = sum(1 for r in astd if r["ast_match"])
        print(f"[强测试] AST 往返一致    : {ok}/{len(astd)} ({ok/len(astd)*100:.2f}%)")

    execed = [r for r in records if r.get("exec_match") is not None]
    if execed:
        ok = sum(1 for r in execed if r["exec_match"])
        print(f"[弱测试] 执行等价(多重集): {ok}/{len(execed)} ({ok/len(execed)*100:.2f}%)")
    ordered = [r for r in records if r.get("exec_ordered") is not None]
    if ordered:
        ok = sum(1 for r in ordered if r["exec_ordered"])
        print(f"[强测试] 执行等价(序敏感): {ok}/{len(ordered)} ({ok/len(ordered)*100:.2f}%)"
              f"   ← 仅统计 gold 含 ORDER BY 的 {len(ordered)} 条")

    # [NEW-4] 弱测试占比
    rows = [r["rows"] for r in records if r.get("rows") is not None]
    if rows:
        z = sum(1 for x in rows if x == 0)
        one = sum(1 for x in rows if x == 1)
        few = sum(1 for x in rows if 2 <= x <= 5)
        print(f"\n执行测试强度分布 (gold 返回行数, 共 {len(rows)} 条):")
        print(f"  0 行  空结果, 零信息量 : {z:6d}  ({z/len(rows)*100:5.2f}%)")
        print(f"  1 行  标量/topn, 弱    : {one:6d}  ({one/len(rows)*100:5.2f}%)")
        print(f"  2-5 行 偏弱            : {few:6d}  ({few/len(rows)*100:5.2f}%)")
        print(f"  >5 行  强              : {len(rows)-z-one-few:6d}  "
              f"({(len(rows)-z-one-few)/len(rows)*100:5.2f}%)")
        print(f"  → 弱测试(0行+1行)合计  : {(z+one)/len(rows)*100:.2f}%")

    skipped = [r for r in records
               if r.get("exec_match") is None and r.get("exec_note")]
    if skipped:
        reasons = Counter(r["exec_note"].split(":")[0].split("(")[0] for r in skipped)
        print(f"\n执行跳过: {len(skipped)} 条  {dict(reasons)}")

    raw_kinds = Counter(ev["kind"] for r in records for ev in r.get("raw_events", []))
    if raw_kinds:
        print("\nraw 逃生舱触发原因 (= IR 待扩展点):")
        for kind, c in raw_kinds.most_common(15):
            print(f"  {kind:38s} x{c}")

    # [NEW-7] 闭集论证材料
    note_kinds = defaultdict(Counter)
    for r in records:
        for nt in r.get("notes", []):
            note_kinds[nt["kind"]][nt["detail"]] += 1
    if note_kinds:
        print("\n[闭集审计] 转换器观测到的开集取值:")
        for kind, c in note_kinds.items():
            vals = ", ".join(v for v, _ in c.most_common(20))
            print(f"  {kind}: {len(c)} 种")
            print(f"    {vals}{' …' if len(c) > 20 else ''}")

    fail_stages = Counter(r["stage"] for r in records if r["class"] == "FAIL")
    if fail_stages:
        print("\n失败阶段分布:", dict(fail_stages))
    print(bar)


# ============================================================ 内置演示
DEMO_SQLS = [
    "SELECT COUNT(*) FROM schools WHERE County = 'Alameda' AND Charter = 1",
    "SELECT sname FROM satscores ORDER BY AvgScrMath DESC LIMIT 5",
    "SELECT s.School, sat.AvgScrMath FROM schools s INNER JOIN satscores sat ON s.CDSCode = sat.cds WHERE s.County = 'Alameda'",
    "SELECT County, COUNT(*) FROM schools GROUP BY County HAVING COUNT(*) > 100",
    "SELECT loan_id FROM loan WHERE amount > (SELECT AVG(amount) FROM loan)",
    "SELECT a.account_id FROM account a WHERE NOT EXISTS (SELECT 1 FROM loan l WHERE l.account_id = a.account_id)",
    "SELECT CAST(SUM(CASE WHEN status = 'A' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) FROM loan",
    "SELECT DISTINCT FundingType FROM schools",
    "SELECT c_id FROM orders WHERE o_amount > 1000 UNION SELECT c_id FROM orders WHERE o_status = 'returned'",
    "SELECT MAX(t.avg_amt) FROM (SELECT c_region, AVG(o_amount) AS avg_amt FROM orders GROUP BY c_region) t",
    "WITH t AS (SELECT c_region, SUM(o_amount) AS amt FROM orders GROUP BY c_region) SELECT c_region, RANK() OVER (ORDER BY amt DESC) FROM t",
    "SELECT name FROM employees WHERE dept IN ('Eng', 'Sales') AND salary BETWEEN 5000 AND 10000",
    "SELECT STRFTIME('%Y', date) AS yr, COUNT(*) FROM loan GROUP BY yr",
    "SELECT IIF(salary > 5000, 'high', 'low') FROM employees",
    "SELECT * FROM t1, t2 WHERE t1.id = t2.id",
    # ---- v1 会静默出错、v2 必须正确的回归用例 ----
    "SELECT a FROM t WHERE a IS NOT 5",
    "SELECT a FROM t WHERE a IS NOT NULL",
    "SELECT a FROM t ORDER BY a ASC NULLS LAST",
    "SELECT a FROM t ORDER BY a DESC NULLS FIRST",
    "SELECT a FROM t1 UNION ALL SELECT a FROM t2 UNION SELECT a FROM t3",
    "SELECT a FROM t LIMIT 3 OFFSET 2",
    "SELECT SUM(x) OVER (PARTITION BY p ORDER BY y ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="数据集 json 路径(BIRD/Spider)")
    ap.add_argument("--db-root", help="数据库根目录(启用执行等价检查)")
    ap.add_argument("--tables", action="append", default=[],
                    help="tables.json。[L4] 传入后可把无表限定的列解析到真实表名，"
                         "这是让列归属可被语法约束的前提。不传则那 15.9% 的"
                         "列引用没有 table 字段")
    ap.add_argument("--limit", type=int, default=0, help="只评前N条(调试用)")
    ap.add_argument("--workers", type=int, default=0,
                    help="并发进程数, 默认=CPU核数, 1=串行")
    ap.add_argument("--sql-timeout", type=float, default=60.0,
                    help="单条SQL执行超时秒数(默认60)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--dedup-sql", action="store_true",
                    help="按 (db_id, gold SQL) 去重, 报模式覆盖率而非样本覆盖率")
    ap.add_argument("--truncate", action="store_true",
                    help="截断保存的SQL到200字符(会导致事后无法复查AST)")
    ap.add_argument("--demo", action="store_true", help="内置SQL演示")
    ap.add_argument("--legacy-dq", action="store_true",
                    help="[FIX-17] 不按 SQLite 双引号回退消解字符串值(复现 v4 的 "
                         "cov_*_l4.json)：转换器保留 quoted 列节点，AST 判据不用规则⑫")
    ap.add_argument("--out", default="coverage_report.json")
    args = ap.parse_args()
    sqlite_dq = not args.legacy_dq

    schemas = {}
    if args.tables:
        from sql_to_ir import schema_from_tables
        for tp in args.tables:
            for db in json.loads(Path(tp).read_text(encoding="utf-8")):
                schemas[db["db_id"]] = schema_from_tables(db)
        print(f"载入 schema: {len(schemas)} 个库 (启用 L4 表名解析)")

    if args.demo:
        tasks = [(i, i, "", sql, "", None, args.sql_timeout, args.truncate, None,
                  sqlite_dq)
                 for i, sql in enumerate(DEMO_SQLS)]
        title = "(demo)"
    else:
        if not args.data:
            ap.error("需要 --data 或 --demo")
        items = load_dataset(Path(args.data))
        if args.dedup_sql:
            seen, uniq = set(), []
            for it in items:
                key = (it[1], " ".join(it[2].split()).lower())
                if key not in seen:
                    seen.add(key)
                    uniq.append(it)
            print(f"去重: {len(items)} → {len(uniq)} 条唯一 (db_id, SQL)")
            items = uniq
        if args.limit:
            items = items[: args.limit]
        db_root = Path(args.db_root) if args.db_root else None
        tasks = []
        for seq, (qid, db_id, sql, question) in enumerate(items):
            dbp = str(db_root / db_id / f"{db_id}.sqlite") if db_root else None
            tasks.append((seq, qid, db_id, sql, question, dbp,
                          args.sql_timeout, args.truncate,
                          schemas.get(db_id), sqlite_dq))
        title = f"({Path(args.data).name}{', 去重' if args.dedup_sql else ''})"

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 4)
    workers = min(workers, len(tasks)) or 1
    print(f"样本数: {len(tasks)} | 并发进程: {workers} | SQL超时: {args.sql_timeout}s")

    prog = Progress(len(tasks), log_every=args.log_every)
    records = []
    t0 = time.time()
    if workers == 1:
        for t in tasks:
            rec = evaluate_one(t)
            records.append(rec)
            prog.update(rec)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(evaluate_one, t) for t in tasks]
            for fut in as_completed(futures):
                rec = fut.result()
                records.append(rec)
                prog.update(rec)

    records.sort(key=lambda r: r["seq"])
    for r in records:
        r.pop("seq", None)

    print(f"\n总耗时: {time.time()-t0:.1f} 秒")
    summarize(records, title)
    Path(args.out).write_text(
        json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"明细已写入: {args.out}")
    print(f"下一步: python audit_ir.py {args.out}")


if __name__ == "__main__":
    main()
