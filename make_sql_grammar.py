"""
SQL 约束解码语法生成器 (make_sql_grammar.py)
=============================================

为“SQL + 约束解码”基线按库生成 xgrammar EBNF 语法，补齐 2×2 设计中缺的一格：

              无约束      有约束
    SQL       A 组        本脚本（SQL-C 组）
    IR        C 组        D 组（L4）

约束边界尽量与 IR 的 L4 档对齐，使两条路线的差别只来自表示本身：

  · 表名     FROM/JOIN 中只能出现当前库的表（L4：source.table.name 为表名枚举）
  · 列名     只能是当前库中存在的列（L3/L4：列名枚举）
  · 函数     闭集与 IR 相同：ir_schema 的 24 个函数，加上 IIF、SUBSTRING
            （sql_to_ir 把二者分别转为 CASE 与 SUBSTR，IR 能表达同样的查询）
  · CAST     目标类型与 IR 相同：归一后为 REAL / INTEGER / TEXT / DATE 的写法
  · 别名引用  只在 ORDER BY、GROUP BY 顶层允许任意标识符（L4 的 aliasref）
  · CTE      不支持（L4 的 FROM 只能引用真实表名，CTE 名不可引用，效果相同）

与 L4 的一处结构性差别：SQL 列引用通过别名（T1.col）间接指向表，别名在 FROM
中定义、在 SELECT 中先用，绑定关系依赖上下文，上下文无关文法无法表达。因此本
语法只能保证“列在库中存在”（L3 等价），不能保证“列属于所限定的表”；IR 的列
节点直接携带真实表名，L4 才能按表枚举列。PICARD 的带守卫模式在文法之外用增
量解析器维护别名表来做这一步。

字符串字面量同时接受单引号与双引号（Spider gold 大量用双引号包字符串，依赖
SQLite 的标识符回退），这与 IR 的 literal 节点可以取任意字符串对应。

用法:
  python make_sql_grammar.py --ir-schema ir_schema.json \\
      --tables $DATA/bird/dev_tables.json --all --out $OUT/grammars_sql
  # 验收：gold SQL 的接受率（需要 xgrammar）
  python make_sql_grammar.py ... --validate $DATA/bird/dev.json
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# make_grammar.py 中标注为 gold 标注错误、不进入生成语法的函数
DIRTY = {"REL", "DATEDIFF", "TIMESTAMPDIFF", "NOW"}
EXTRA_FUNCS = ["IIF", "SUBSTRING"]
# IR 的 cast 目标为 REAL / INTEGER / TEXT / DATE；sql_to_ir 用 sqlglot 的 SQLite
# 方言输出类型名，下列写法都会被归一为这四种之一（sqlglot 30.x 实测），IR 能表达，
# 因此 SQL 语法同样放行。带长度参数的写法（VARCHAR(10) -> TEXT(10)）不在闭集内。
CAST_TYPES = ["REAL", "FLOAT", "DOUBLE PRECISION", "DOUBLE", "NUMERIC", "DECIMAL",
              "NUMBER", "INTEGER", "INT", "BIGINT", "SMALLINT", "BOOLEAN",
              "TEXT", "VARCHAR", "CHAR", "STRING", "DATE"]
BARE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def ci(word):
    """大小写不敏感的 EBNF 片段：SELECT -> [Ss][Ee]..."""
    parts = []
    buf = ""
    for ch in word:
        if ch.isascii() and ch.isalpha():
            if buf:
                parts.append(lit(buf))
                buf = ""
            parts.append(f"[{ch.upper()}{ch.lower()}]")
        else:
            buf += ch
    if buf:
        parts.append(lit(buf))
    return " ".join(parts) if parts else '""'


def lit(s):
    """EBNF 字符串字面量，转义反斜杠与双引号。"""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def alt(items):
    items = list(items)
    return "(" + " | ".join(items) + ")" if items else '""'


def load_funcs(ir_schema):
    d = json.loads(Path(ir_schema).read_text(encoding="utf-8"))
    fs = d["definitions"]["func_name"]["enum"]
    fs = [f for f in fs if f not in DIRTY]
    # CURRENT_TIMESTAMP 在 SQL 中是关键字而非函数调用，单独处理
    return sorted(set(fs + EXTRA_FUNCS) - {"CURRENT_TIMESTAMP"})


def load_tables(paths):
    out = {}
    for p in paths:
        for db in json.loads(Path(p).read_text(encoding="utf-8")):
            out[db["db_id"]] = db
    return out


KEYWORDS = ["SELECT", "DISTINCT", "ALL", "FROM", "WHERE", "GROUP", "BY",
            "HAVING", "ORDER", "LIMIT", "OFFSET", "UNION", "INTERSECT",
            "EXCEPT", "AS", "ON", "USING", "JOIN", "INNER", "LEFT", "RIGHT",
            "FULL", "OUTER", "CROSS", "NATURAL", "AND", "OR", "NOT", "IN",
            "IS", "NULL", "LIKE", "GLOB", "ESCAPE", "BETWEEN", "EXISTS",
            "CASE", "WHEN", "THEN", "ELSE", "END", "CAST", "ASC", "DESC",
            "NULLS", "FIRST", "LAST", "OVER", "PARTITION", "ROWS", "RANGE",
            "GROUPS", "UNBOUNDED", "PRECEDING", "FOLLOWING", "CURRENT",
            "ROW", "TRUE", "FALSE", "CURRENT_TIMESTAMP", "CURRENT_DATE",
            "CURRENT_TIME", "ISNULL", "NOTNULL", "FILTER"]


def build_grammar(db, funcs):
    tnames = db["table_names_original"]
    cnames = sorted({c for t, c in db["column_names_original"] if t >= 0},
                    key=str.lower)

    def name_rules(prefix, names):
        bare = [n for n in names if BARE_RE.match(n)]
        inner = alt(ci(n) for n in names)
        rules = [f"{prefix}-inner ::= {inner}"]
        forms = [f'"`" {prefix}-inner "`"', f'"\\"" {prefix}-inner "\\""',
                 f'"[" {prefix}-inner "]"']
        if bare:
            rules.append(f"{prefix}-bare ::= {alt(ci(n) for n in bare)}")
            forms.insert(0, f"{prefix}-bare")
        rules.append(f"{prefix} ::= {' | '.join(forms)}")
        return rules

    R = []
    A = R.append
    A('root ::= _ compound (_ ";")? _')
    # 空白只允许单个空格：训练目标经过空白归一化（build_sft_data: ' '.join(sql.split())），
    # 模型无约束输出 4102 条中无换行、制表符或连续空格。任意空白 [ \t\n]* 会使 Earley
    # 状态大量歧义，单 token 掩码耗时 18.3 ms；收紧后为 3.4 ms，gold 接受率不变。
    A('_ ::= " "?')
    A('__ ::= " "')
    for k in KEYWORDS:
        A(f"K-{k.replace('_', '-')} ::= {ci(k)}")

    # ---- 查询 ----
    A("compound ::= select-core (__ compound-op __ select-core)* order-by? limit?")
    A("compound-op ::= K-UNION (__ K-ALL)? | K-INTERSECT | K-EXCEPT")
    A("select-core ::= K-SELECT (__ (K-DISTINCT | K-ALL))? _ result-cols "
      "(_ K-FROM __ from-clause)? (__ K-WHERE _ expr)? "
      "(__ K-GROUP __ K-BY __ group-items (__ K-HAVING _ expr)?)?")
    A('result-cols ::= result-col (_ "," _ result-col)*')
    A('result-col ::= "*" | free-ident "." "*" | expr alias-def?')
    # “)as cnt” 这类右括号后不留空格的 AS 在训练语料中存在，须接受
    A("alias-def ::= __ (K-AS __)? free-ident | _ K-AS (__ free-ident | _ quoted-ident)")
    A('group-items ::= group-item (_ "," _ group-item)*')
    A("group-item ::= expr | free-ident")
    A('order-by ::= __ K-ORDER __ K-BY __ order-item (_ "," _ order-item)*')
    A("order-item ::= (expr | free-ident) (__ (K-ASC | K-DESC))? "
      "(__ K-NULLS __ (K-FIRST | K-LAST))?")
    A('limit ::= __ K-LIMIT __ int-lit ((_ "," _ int-lit) | (__ K-OFFSET __ int-lit))?')

    # ---- FROM ----
    A("from-clause ::= table-or-sub join-part*")
    A('table-or-sub ::= table-name table-alias? '
      '| "(" _ compound _ ")" table-alias? '
      '| "(" _ from-clause _ ")"')
    A("table-alias ::= __ (K-AS __)? free-ident | _ K-AS (__ free-ident | _ quoted-ident)")
    A('join-part ::= _ "," _ table-or-sub '
      "| __ join-op __ table-or-sub join-constraint?")
    A("join-op ::= (K-NATURAL __)? ((K-LEFT | K-RIGHT | K-FULL) (__ K-OUTER)? __ "
      "| K-INNER __ | K-CROSS __)? K-JOIN")
    A('join-constraint ::= __ K-ON _ expr '
      '| __ K-USING _ "(" _ col-name (_ "," _ col-name)* _ ")"')

    # ---- 表达式（按优先级分层，减少歧义） ----
    A("expr ::= and-expr (_ K-OR _ and-expr)*")
    A("and-expr ::= not-expr (_ K-AND _ not-expr)*")
    A("not-expr ::= (K-NOT _)* pred-expr")
    A("pred-expr ::= add-expr pred-tail*")
    A('pred-tail ::= _ cmp-op _ add-expr '
      "| __ (K-NOT __)? (K-LIKE | K-GLOB) _ add-expr (__ K-ESCAPE _ add-expr)? "
      '| __ (K-NOT __)? K-IN _ "(" _ (compound | expr-list)? _ ")" '
      "| __ (K-NOT __)? K-BETWEEN _ add-expr __ K-AND _ add-expr "
      "| __ K-IS (__ K-NOT)? _ add-expr "
      "| __ K-ISNULL | __ K-NOTNULL | __ K-NOT __ K-NULL")
    A('cmp-op ::= "==" | "=" | "!=" | "<>" | "<=" | ">=" | "<" | ">"')
    A('add-expr ::= mul-expr (_ ("+" | "-" | "||") _ mul-expr)*')
    A('mul-expr ::= unary (_ ("*" | "/" | "%") _ unary)*')
    A('unary ::= (("-" | "+") _)* primary')
    A('primary ::= literal | col-ref | func-call | cast-expr | case-expr '
      '| "(" _ expr _ ")" | "(" _ compound _ ")" '
      '| K-EXISTS _ "(" _ compound _ ")" '
      "| K-CURRENT-TIMESTAMP | K-CURRENT-DATE | K-CURRENT-TIME")
    A('expr-list ::= expr (_ "," _ expr)*')
    A('func-call ::= func-name _ "(" _ ("*" | (K-DISTINCT __)? expr-list)? _ ")" '
      "(__ K-OVER _ window-spec)?")
    A("func-name ::= " + alt(ci(f) for f in funcs))
    A('window-spec ::= "(" _ (K-PARTITION __ K-BY __ expr-list _)? '
      "(K-ORDER __ K-BY __ order-item (_ \",\" _ order-item)* _)? "
      '(frame-spec _)? ")"')
    A("frame-spec ::= (K-ROWS | K-RANGE | K-GROUPS) __ "
      "(K-BETWEEN __ frame-bound __ K-AND __ frame-bound | frame-bound)")
    A("frame-bound ::= K-UNBOUNDED __ (K-PRECEDING | K-FOLLOWING) "
      "| K-CURRENT __ K-ROW | int-lit __ (K-PRECEDING | K-FOLLOWING)")
    A('cast-expr ::= K-CAST _ "(" _ expr __ K-AS __ cast-type _ ")"')
    A("cast-type ::= " + alt(ci(t) for t in CAST_TYPES))
    A("case-expr ::= K-CASE (__ expr)? (__ K-WHEN _ expr __ K-THEN _ expr)+ "
      "(__ K-ELSE _ expr)? __ K-END")

    # ---- 字面量与标识符 ----
    A("literal ::= num-lit | sq-string | dq-string | K-NULL | K-TRUE | K-FALSE")
    A(r'num-lit ::= [0-9]+ ("." [0-9]*)? ([eE] [+\-]? [0-9]+)? | "." [0-9]+')
    A("int-lit ::= [0-9]+")
    A(r"""sq-string ::= "'" ([^'] | "''")* "'" """.strip())
    A(r'dq-string ::= "\"" ([^"] | "\"\"")* "\""')
    A('col-ref ::= free-ident "." col-name | col-name')
    A(r'free-ident ::= [A-Za-z_] [A-Za-z0-9_]* | quoted-ident')
    A(r'quoted-ident ::= "`" [^`]+ "`" | "\"" [^"]+ "\"" | "[" [^\]]+ "]"')
    R.extend(name_rules("table-name", tnames))
    R.extend(name_rules("col-name", cnames))
    return "\n".join(R) + "\n"


def norm_sql(s):
    """与训练目标一致：空白归一化（build_sft_data: ' '.join(sql.split())）。"""
    return " ".join((s or "").split())


def validate(grammars, data_path, limit=0, show=15):
    import xgrammar as xgr
    from xgrammar.testing import _is_grammar_accept_string
    rows = json.loads(Path(data_path).read_text(encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    compiled = {}
    ok = 0
    bad = []
    per_db = Counter()
    for i, r in enumerate(rows):
        db = r["db_id"]
        sql = norm_sql(r.get("SQL") or r.get("query") or r.get("sql") or
                       r.get("pred") or "")
        if db not in grammars:
            continue
        if db not in compiled:
            compiled[db] = xgr.Grammar.from_ebnf(grammars[db])
        if _is_grammar_accept_string(compiled[db], sql):
            ok += 1
        else:
            bad.append((i, db, sql))
            per_db[db] += 1
    n = ok + len(bad)
    print(f"接受 {ok}/{n} = {ok / max(n, 1) * 100:.2f}%")
    for i, db, sql in bad[:show]:
        print(f"  ✗ [{i}] {db}: {sql[:200]}")
    return ok, n, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir-schema", required=True)
    ap.add_argument("--tables", action="append", required=True)
    ap.add_argument("--db-id", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--validate", action="append", default=[],
                    help="dev.json / preds.jsonl（jsonl 取 pred 字段）")
    ap.add_argument("--show", type=int, default=15)
    ap.add_argument("--bad-out", default=None, help="未接受样本写入此 json")
    args = ap.parse_args()

    funcs = load_funcs(args.ir_schema)
    tables = load_tables(args.tables)
    ids = sorted(tables) if args.all else [args.db_id]
    grammars = {d: build_grammar(tables[d], funcs) for d in ids}
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for d, g in grammars.items():
            (out / f"{d}.sql.ebnf").write_text(g, encoding="utf-8")
        sizes = [len(g) for g in grammars.values()]
        print(f"写出 {len(grammars)} 份语法到 {out}  "
              f"({min(sizes) / 1024:.1f}–{max(sizes) / 1024:.1f} KB)")
    all_bad = {}
    for v in args.validate:
        print(f"\n== 验收 {v}")
        p = Path(v)
        if p.suffix == ".jsonl":
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            tmp = p.with_suffix(".tmp_validate.json")
            tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            _, _, bad = validate(grammars, tmp, show=args.show)
            tmp.unlink()
        else:
            _, _, bad = validate(grammars, p, show=args.show)
        all_bad[v] = bad
    if args.bad_out:
        Path(args.bad_out).write_text(json.dumps(all_bad, ensure_ascii=False, indent=1),
                                      encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
