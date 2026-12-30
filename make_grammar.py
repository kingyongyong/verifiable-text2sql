"""
约束解码语法生成器 (make_grammar.py)
=====================================

把 IR 的闭集词表 + 当前数据库的表名列名，编译成解码语法。
结果:**非法列名在语法上不可达** —— 不是"概率降低"，是"走不到那条路"。

这是 SQL 生成路线结构上拿不到的能力:SQL 的词表是开放的
(SQLite 内置函数 200+，列名任意)，无法用有限语法覆盖。
而本 IR 只有 77 个 token，加上按库注入的标识符即可完全封闭。

四个约束级别(逐级收紧，论文 3.3 节；实验用 L4，命令行加 --l4):

  L1  JSON 结构合法                → 格式错误 = 0
  L2  + 节点 tag / 函数名 / 运算符  → 非法 tag、编造函数 = 0
  L3  + 当前库的表名列名           → **列幻觉 = 0**
  L4  + 列—表绑定                  → 列名只能出现在声明了其所属表的列节点中
                                     （_l4_column_branches，每张表一个分支）

L4 不检查"该表是否出现在 FROM 里"(列作用域约束)，那需要解码时维护状态，未实现，
论文列为后续工作。

同时产出两种格式，覆盖不同推理栈:
  .gbnf         llama.cpp / vLLM guided decoding
  .schema.json  xgrammar / outlines（可配 transformers，本项目的 hf 后端走这条）

用法:
  # 为单个库生成（L3）
  python make_grammar.py --ir-schema ir_schema.json \\
      --tables $DATA/bird/dev_tables.json --db-id california_schools \\
      --out grammars/

  # 为 tables.json 里全部库批量生成
  python make_grammar.py --ir-schema ir_schema.json \\
      --tables $DATA/bird/dev_tables.json --all --out grammars/

  # 只做 L2（不注入标识符，全库通用）
  python make_grammar.py --ir-schema ir_schema.json --level 2 --out grammars/

  # 用 gold IR 验证语法正确性（关键验收步骤）
  python make_grammar.py --ir-schema ir_schema.json \\
      --tables $DATA/bird/dev_tables.json --all --out grammars/ \\
      --validate cov_bird_dev.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------- 默认闭集
# 与 audit_ir.py --emit-schema 的产物对应。这里的默认值仅在没传
# --ir-schema 时使用，正式使用应以实测词表为准。
DEFAULTS = {
    "expr_tag": ["column", "star", "literal", "keyword", "func", "window",
                 "binop", "neg", "case", "cast", "subquery", "cond"],
    "cond_tag": ["compare", "and", "or", "not", "in", "exists", "between",
                 "is_null", "truthy"],
    "source_tag": ["table", "subquery", "join"],
    "compare_op": ["=", "!=", "<", "<=", ">", ">=", "LIKE", "IS", "IS NOT"],
    "binop_op": ["+", "-", "*", "/", "||"],
    "join_type": ["inner", "left", "right", "full", "cross"],
    "set_op_op": ["union", "union_all", "intersect", "except"],
    "order_dir": ["asc", "desc"],
    "cast_to": ["REAL", "INTEGER", "TEXT", "DATE"],
    "func_name": ["COUNT", "SUM", "AVG", "MIN", "MAX"],
}

# 源于 gold 标注错误、不应进入生成语法的取值
DIRTY = {"REL", "DATEDIFF", "TIMESTAMPDIFF", "NOW"}


def load_vocab(path, drop_dirty=True):
    """读 ir_schema.json，取出各槽位的 enum。"""
    v = dict(DEFAULTS)
    if path:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        for k, spec in d.get("definitions", {}).items():
            if "enum" in spec:
                vals = spec["enum"]
                if drop_dirty:
                    vals = [x for x in vals if x not in DIRTY]
                v[k] = sorted(set(vals))
    # 这几个槽位可能不在实测词表里(基准中未出现)，但 IR 支持，补上
    v.setdefault("expr_tag", DEFAULTS["expr_tag"])
    for tag in ("neg", "keyword"):
        if tag not in v["expr_tag"]:
            v["expr_tag"] = sorted(set(v["expr_tag"] + [tag]))
    return v


def _ci_pattern(name):
    """把标识符编译成大小写不敏感的正则。

    SQLite 标识符大小写不敏感，gold SQL 里的写法与 tables.json 常不一致:
      tables.json: frequency   →  gold SQL: Frequency / FREQUENCY / frequency
    枚举"原样/全小写/全大写"三种变体覆盖不全(首字母大写就漏了)，实测
    BIRD dev 因此有 57 条 gold 通不过。改用正则做完备的大小写不敏感匹配。

    注意仍是**封闭**的:只有真实存在的列名(的任意大小写写法)才匹配，
    编造的列名依然不可达 —— 幻觉封闭性没有任何损失。
    """
    esc = re.escape(name)
    # re.escape 会转义一些在**字符类之外**并不特殊的字符:
    #   空格 → `\ `   连字符 → `\-`   等等
    # xgrammar 的正则引擎不认 `\ `，会打印
    #   "Escape sequence '\ ' is not recognized"
    # 虽然它降级为匹配字面字符(行为正确)，但会刷屏，且依赖一个"未定义
    # 但恰好正确"的行为，换版本可能变。这里主动去掉这些多余转义。
    for ch in " -&~#<>!\"%',/:;=@`":
        esc = esc.replace("\\" + ch, ch)

    out = []
    i = 0
    while i < len(esc):
        ch = esc[i]
        if ch == "\\" and i + 1 < len(esc):        # 保留真正需要的转义
            out.append(esc[i:i + 2]); i += 2; continue
        if ch.isalpha():
            out.append(f"[{ch.lower()}{ch.upper()}]")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _ident_regex(names):
    """一组标识符 → 一条大小写不敏感的完整匹配正则。"""
    if not names:
        return None
    # 长的排前面，避免正则交替时短的先匹配导致截断
    alts = "|".join(_ci_pattern(n) for n in sorted(set(names), key=len, reverse=True))
    return f"^(?:{alts})$"


def _case_variants(names):
    """GBNF 侧仍需字面量枚举(GBNF 不支持正则)，给出常见三种写法。"""
    out = set()
    for n in names:
        out.update({n, n.lower(), n.upper(),
                    n[:1].upper() + n[1:] if n else n})
    return sorted(out)


def load_db_idents(tables_path, db_id, case_variants=True):
    """取某个库的表名与列名。这是 L3 的关键 —— 注入后列幻觉在语法上不可达。"""
    for db in json.loads(Path(tables_path).read_text(encoding="utf-8")):
        if db["db_id"] != db_id:
            continue
        tables = list(db["table_names_original"])
        cols, by_table = set(), defaultdict(set)
        for tid, c in db["column_names_original"]:
            if tid < 0:
                continue
            cols.add(c)
            by_table[tables[tid]].add(c)
        t_out = _case_variants(tables) if case_variants else sorted(tables)
        c_out = _case_variants(cols) if case_variants else sorted(cols)
        return {"tables": t_out, "columns": c_out,          # GBNF 用(字面量)
                "tab_re": _ident_regex(tables),             # JSON Schema 用(正则)
                "col_re": _ident_regex(cols),
                "by_table": {k: sorted(v) for k, v in by_table.items()},
                "n_tables": len(tables), "n_cols": len(cols)}
    raise KeyError(f"tables.json 里没有 db_id={db_id}")


# ================================================================ GBNF
def _g(s):
    """GBNF 字面量转义。"""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _alt(name, values):
    """生成一条候选式: name ::= "\"a\"" | "\"b\"" """
    if not values:
        return f'{name} ::= string'
    body = " | ".join(f'"\\"{_g(v)}\\""' for v in values)
    return f"{name} ::= {body}"


def build_gbnf(vocab, idents=None):
    """生成 GBNF 语法。idents 为 None 时是 L2，否则 L3。"""
    L = []
    A = L.append

    A("# ============================================================")
    A("# IR 约束解码语法 (GBNF)")
    A(f"# 级别: {'L3 (含库标识符)' if idents else 'L2 (通用)'}")
    A("# 由 make_grammar.py 自动生成，勿手改")
    A("# ============================================================")
    A("")
    A("root ::= query")
    A("")

    # ---- 词法 ----
    A("# ---------- 基础词法 ----------")
    A(r'ws ::= ""')
    A(r'string ::= "\"" char* "\""')
    A(r'char ::= [^"\\] | "\\" ["\\/bfnrt]')
    A(r'int ::= "-"? ([0-9] | [1-9] [0-9]*)')
    A(r'number ::= int ("." [0-9]+)? ([eE] [-+]? [0-9]+)?')
    A(r'bool ::= "true" | "false"')
    A(r'null ::= "null"')
    A("")

    # ---- 闭集枚举 ----
    A("# ---------- 闭集枚举（IR 的全部合法取值）----------")
    A(_alt("cmpop", vocab["compare_op"]))
    A(_alt("binop", vocab["binop_op"]))
    A(_alt("jointype", vocab["join_type"]))
    A(_alt("setop", vocab["set_op_op"]))
    A(_alt("dir", vocab["order_dir"]))
    A(_alt("nulls", ["first", "last"]))
    A(_alt("castto", vocab["cast_to"]))
    A(_alt("funcname", vocab["func_name"]))
    A(_alt("framekind", ["ROWS", "RANGE", "GROUPS"]))
    A("")

    # ---- 标识符（L3 的核心）----
    A("# ---------- 标识符 ----------")
    if idents:
        A("# L3: 只允许当前库中真实存在的表名/列名 → 幻觉在语法上不可达")
        A(_alt("tablename", idents["tables"]))
        A(_alt("colname", idents["columns"]))
    else:
        A("# L2: 标识符不受限（未注入库 schema）")
        A("tablename ::= string")
        A("colname ::= string")
    A("aliasname ::= string")
    A("# column.table 装的是别名(T1/T2/...)，模型自己起名，无法预先枚举")
    A("tabref ::= string")
    A("")

    # ---- 表达式 ----
    A("# ---------- 表达式 ----------")
    A("expr ::= e-column | e-star | e-literal | e-keyword | e-func | e-window")
    A("       | e-binop | e-neg | e-case | e-cast | e-subquery | e-cond")
    A("")
    A(r'e-column ::= "{\"expr\":\"column\",\"name\":" colname '
      r'(",\"table\":" tabref)? (",\"quoted\":" bool)? '
      r'(",\"table_quoted\":" bool)? "}"')
    A(r'e-star ::= "{\"expr\":\"star\"" (",\"table\":" tabref)? "}"')
    A(r'e-literal ::= "{\"expr\":\"literal\",\"value\":" litval "}"')
    A(r'litval ::= string | number | bool | null')
    A(r'e-keyword ::= "{\"expr\":\"keyword\",\"name\":" string "}"')
    A(r'e-func ::= "{\"expr\":\"func\",\"name\":" funcname '
      r'",\"args\":" exprlist (",\"distinct\":" bool)? "}"')
    A(r'e-binop ::= "{\"expr\":\"binop\",\"op\":" binop '
      r'",\"left\":" expr ",\"right\":" expr "}"')
    A(r'e-neg ::= "{\"expr\":\"neg\",\"operand\":" expr "}"')
    A(r'e-cast ::= "{\"expr\":\"cast\",\"to\":" castto ",\"operand\":" expr "}"')
    A(r'e-subquery ::= "{\"expr\":\"subquery\",\"query\":" query "}"')
    A(r'e-cond ::= "{\"expr\":\"cond\",\"cond\":" cond "}"')
    A(r'e-case ::= "{\"expr\":\"case\",\"cases\":" caselist '
      r'(",\"else\":" expr)? "}"')
    A(r'caselist ::= "[" casearm ("," casearm)* "]"')
    A(r'casearm ::= "{\"when\":" cond ",\"then\":" expr "}"')
    A(r'e-window ::= "{\"expr\":\"window\",\"func\":" expr '
      r'(",\"partition_by\":" exprlist)? (",\"order_by\":" orderlist)? '
      r'(",\"frame\":" frame)? "}"')
    A(r'frame ::= "{\"kind\":" framekind (",\"start\":" string)? '
      r'(",\"start_side\":" string)? (",\"end\":" string)? '
      r'(",\"end_side\":" string)? "}"')
    A(r'exprlist ::= "[" (expr ("," expr)*)? "]"')
    A("")

    # ---- 条件 ----
    A("# ---------- 条件 ----------")
    A("cond ::= c-compare | c-and | c-or | c-not | c-in | c-exists")
    A("       | c-between | c-isnull | c-truthy")
    A("")
    A(r'c-compare ::= "{\"cond\":\"compare\",\"op\":" cmpop '
      r'",\"left\":" expr ",\"right\":" expr "}"')
    A(r'c-and ::= "{\"cond\":\"and\",\"operands\":" condlist2 "}"')
    A(r'c-or ::= "{\"cond\":\"or\",\"operands\":" condlist2 "}"')
    A(r'condlist2 ::= "[" cond ("," cond)+ "]"')
    A(r'c-not ::= "{\"cond\":\"not\",\"operand\":" cond "}"')
    A(r'c-in ::= "{\"cond\":\"in\",\"expr\":" expr '
      r'"," ( "\"values\":" exprlist | "\"subquery\":" query ) '
      r'(",\"negated\":" bool)? "}"')
    A(r'c-exists ::= "{\"cond\":\"exists\",\"subquery\":" query '
      r'(",\"negated\":" bool)? "}"')
    A(r'c-between ::= "{\"cond\":\"between\",\"expr\":" expr '
      r'",\"low\":" expr ",\"high\":" expr "}"')
    A(r'c-isnull ::= "{\"cond\":\"is_null\",\"expr\":" expr '
      r'(",\"negated\":" bool)? "}"')
    A(r'c-truthy ::= "{\"cond\":\"truthy\",\"expr\":" expr "}"')
    A("")

    # ---- 数据源 ----
    A("# ---------- 数据源 ----------")
    A("source ::= s-table | s-subquery | s-join")
    A(r's-table ::= "{\"source\":\"table\",\"name\":" tablename '
      r'(",\"alias\":" aliasname)? (",\"quoted\":" bool)? "}"')
    A(r's-subquery ::= "{\"source\":\"subquery\",\"query\":" query '
      r'(",\"alias\":" aliasname)? "}"')
    A(r's-join ::= "{\"source\":\"join\",\"join_type\":" jointype '
      r'",\"left\":" source ",\"right\":" source '
      r'( ",\"on\":" cond | ",\"using\":" collist )? "}"')
    A(r'collist ::= "[" colname ("," colname)* "]"')
    A("")

    # ---- 查询 ----
    A("# ---------- 查询 ----------")
    A("query ::= q-select | q-setop")
    A(r'q-select ::= "{\"type\":\"query\"" '
      r'(",\"with\":" ctelist)? (",\"distinct\":" bool)? '
      r'",\"select\":" selectlist '
      r'(",\"from\":" source)? (",\"where\":" cond)? '
      r'(",\"group_by\":" exprlist-g)? (",\"having\":" cond)? '
      r'(",\"order_by\":" orderlist)? (",\"limit\":" int)? '
      r'(",\"offset\":" int)? "}"')
    A(r'q-setop ::= "{\"type\":\"query\",\"set_op\":{\"op\":" setop '
      r'",\"operands\":" querylist2 "}" '
      r'(",\"order_by\":" orderlist)? (",\"limit\":" int)? '
      r'(",\"offset\":" int)? "}"')
    A(r'querylist2 ::= "[" query ("," query)+ "]"')
    A(r'selectlist ::= "[" selitem ("," selitem)* "]"')
    A(r'selitem ::= "{\"expr\":" expr (",\"as\":" aliasname)? "}"')
    A(r'orderlist ::= "[" orderitem ("," orderitem)* "]"')
    A(r'orderitem ::= "{\"expr\":" (expr | aliasref) ",\"dir\":" dir '
      r'(",\"nulls\":" nulls)? "}"')
    A(r'# SELECT 别名引用: 只在 order_by/group_by 顶层允许，不带 table、不嵌套')
    A(r'aliasref ::= "{\"expr\":\"column\",\"name\":" string "}"')
    A(r'exprlist-g ::= "[" ((expr|aliasref) ("," (expr|aliasref))*)? "]"')
    A(r'ctelist ::= "[" cte ("," cte)* "]"')
    A(r'cte ::= "{\"name\":" aliasname ",\"query\":" query '
      r'(",\"recursive\":" bool)? "}"')

    return "\n".join(L) + "\n"


# ================================================================ JSON Schema
def _l4_column_branches(idents, ident_regex, ci_pattern):
    """[L4] 每张表一个 column 分支:table 限定到该表，name 限定到该表的列。

    两处细节:
      · 列名用大小写不敏感正则，不用 enum —— gold SQL 写 `Frequency`
        而 tables.json 是 `frequency`，SQLite 不敏感，语法必须都接受。
      · 额外加一个"派生表分支":CTE / FROM 子查询的别名不在库表名里，
        其列名也由查询自己定义，无法枚举。与 L3 的 aliasref 同理 ——
        在派生表边界开口，真实表的位置仍严格封闭。
    """
    # ⚠️⚠️ 属性声明顺序必须与 IR 的实际序列化顺序一致!
    #
    # xgrammar 把 JSON Schema 编译成解码语法时，会按 properties 的**声明顺序**
    # 约束 key 的出现次序。sql_to_ir 产出的 column 节点顺序是:
    #     expr → name → quoted → table → occ → table_quoted
    # 而模型学到的也是这个顺序。
    #
    # 早期版本把 table 写在第二位，模型输出 "name" 时所有带表的分支立刻失配，
    # 只剩"裸列"分支可走 —— 实测 100% 的列都丢了 table 字段，JOIN 查询全部
    # 报 ambiguous column name，EX 从 45.56% 崩到 21.54%。
    #
    # 这是约束解码里极易踩、且症状具有强迷惑性的一个坑:语法在 jsonschema
    # 校验下完全正确(gold 通过率 97.72%)，但在 FSM 编译下行为完全不同。
    branches = [{
        "type": "object", "additionalProperties": False,
        "properties": {
            "expr": {"const": "column"},
            "name": {"type": "string", "pattern": ident_regex(sorted(cs))},
            "quoted": {"type": "boolean"},
            "table": {"type": "string", "pattern": "^(?:%s)$" % ci_pattern(t)},
            "occ": {"type": "integer", "minimum": 1},
            "table_quoted": {"type": "boolean"}},
        "required": ["expr", "name", "table"]}
        for t, cs in idents["by_table"].items()]
    # ⚠️ 这里**不再**为"派生表"开放一个 table 任意 + name 任意的分支。
    #
    # 原设计用负向前瞻 `^(?!(?:真实表名)$).*$` 匹配 CTE / 子查询别名，
    # 但这个口子开得太大:模型写 `T4.amount`、`T.bond_type` 时，T4/T 不是
    # 真实表名，于是走进该分支，列名完全不受约束。实测 D-L4 残留的归属错
    # 里有 19.6% 是从这个洞里漏出去的。
    #
    # 而且 L4 的 IR 语义里，column.table 存的就是**真实表名**，别名只出现在
    # source.table.alias —— 模型输出别名本身就是错的，语法应当拒绝。
    #
    # 代价:CTE / FROM 子查询的派生列无法生成(BIRD dev 约 7.5%)。这类查询
    # 总有不使用派生表的等价写法，因此不影响表达能力，只影响 gold 覆盖率。
    # 需要时用 --grammar-loose 或 build_json_schema(allow_derived=True)。
    # 无表限定的列。仅用于 gold 里确实解析不到归属的少数情况
    # (多表同名列，BIRD dev 约 0.29%)。放在最后，且属性顺序同样对齐。
    branches.append({
        "type": "object", "additionalProperties": False,
        "properties": {
            "expr": {"const": "column"},
            "name": {"type": "string", "pattern": idents["col_re"]},
            "quoted": {"type": "boolean"}},
        "required": ["expr", "name"]})
    return branches


def build_json_schema(vocab, idents=None, allow_derived=False,
                      allow_aliasref=True, l4=False):
    """生成 JSON Schema。xgrammar / outlines 能直接吃，可配 transformers。

    allow_derived 控制标识符封闭性与表达覆盖的权衡:

      False(默认，严格档)
        表名列名严格绑定库 schema，幻觉在语法上不可达。
        代价: 含 CTE / FROM 子查询重命名的查询无法表达 —— 这类查询会引用
        **由查询自己定义**的名字(WITH x AS (SELECT ... AS time_seconds))，
        既不在库 schema 里，也无法预先枚举。实测 BIRD dev 21/1534 = 1.37%。
        这不是实现缺陷，是派生表语义的固有限制。而且这些查询总能改写成
        不用 CTE 的等价形式，模型在严格档下会自然走那条路。

      True(宽松档)
        额外允许任意标识符，覆盖 100% gold，但列名封闭性失效。
        仅作对照与兜底，不用于主实验。

    allow_aliasref 控制 order_by/group_by 顶层是否接受 SELECT 别名:

      True(默认)
        接受 `ORDER BY <SELECT别名>`。代价是这个位置的列名不受约束 ——
        实测 D 组 1532 条里有 2 条(0.13%)在此写出了库中不存在的名字。

      False(生成用的最严档)
        关闭该位置。模型无法引用别名，只能在 ORDER BY 里重复完整表达式 ——
        **语义完全等价**，SQL 一样合法。代价是含别名引用的 gold IR 通不过
        语法(仅影响验证覆盖率，不影响生成)。
        用它可以把真幻觉压到严格的 0.00%。
    """
    S = lambda **kw: kw

    def enum(vals):
        return {"type": "string", "enum": list(vals)}

    # 用 pattern 而非 enum:大小写不敏感且完备，同时语法体积小得多
    # (european_football_2 从 590 个枚举项降到一条正则)
    def _ident(re_key):
        if not idents:
            return {"type": "string"}
        strict = {"type": "string", "pattern": idents[re_key]}
        return {"anyOf": [strict, {"type": "string"}]} if allow_derived else strict

    ident_col = _ident("col_re")
    # 真实表名(出现在 source.table.name / from 里)
    ident_tab = _ident("tab_re")
    # column.table 字段装的是**别名**(T1/T2/s/sch...)而不是真实表名。
    # 把它约束成表名 enum 会让所有带别名的 gold IR 通不过 —— 实测 11 条里
    # 有 1 条因此失败。别名是模型自己起的，无法预先枚举，只能放开。
    # 代价: L3 档不约束列的归属，只保证"列名存在性"封闭。
    # 归属由 L4 档处理(见下方 _l4_column_branches，此时 table 存真实表名)。
    tabref = {"type": "string"}

    def obj(tag_field, tag_val, props, required=None):
        p = {tag_field: {"const": tag_val}}
        p.update(props)
        return {"type": "object", "additionalProperties": False,
                "properties": p,
                "required": [tag_field] + (required or [])}

    EXPR = {"$ref": "#/$defs/expr"}
    COND = {"$ref": "#/$defs/cond"}
    SRC = {"$ref": "#/$defs/source"}
    QRY = {"$ref": "#/$defs/query"}
    LIT = {"type": ["string", "number", "boolean", "null"]}
    # order_by / group_by 顶层的表达式:是否放行 SELECT 别名引用
    ORD_EXPR = ({"anyOf": [EXPR, {"$ref": "#/$defs/aliasref"}]}
                if allow_aliasref else EXPR)


    defs = {
        "expr": {"anyOf": [
            # [L4] 列的归属约束:IR 里 table 存真实表名，因此可以给每张表
            # 绑定各自的列 enum —— "列属于哪张表"从运行时检查降解为静态语法。
            # 这是本 IR 设计相对 PICARD(靠自研增量解析器做运行时状态跟踪)
            # 的实现路径差异。
            # 实测归属错占 8.22%，是真幻觉(0.13%)的 63 倍，是最大的剩余错误。
            *(_l4_column_branches(idents, _ident_regex, _ci_pattern)
              if (idents and l4) else
              [obj("expr", "column", {
                  "name": ident_col, "table": tabref,
                  "occ": {"type": "integer", "minimum": 1},
                  "quoted": {"type": "boolean"},
                  "table_quoted": {"type": "boolean"}}, ["name"])]),
            obj("expr", "star", {"table": tabref}),
            obj("expr", "literal", {"value": LIT}, ["value"]),
            obj("expr", "keyword", {"name": {"type": "string"}}, ["name"]),
            obj("expr", "func", {
                "name": enum(vocab["func_name"]),
                "args": {"type": "array", "items": EXPR},
                "distinct": {"type": "boolean"}}, ["name", "args"]),
            obj("expr", "binop", {
                "op": enum(vocab["binop_op"]),
                "left": EXPR, "right": EXPR}, ["op", "left", "right"]),
            obj("expr", "neg", {"operand": EXPR}, ["operand"]),
            obj("expr", "cast", {
                "to": enum(vocab["cast_to"]), "operand": EXPR}, ["to", "operand"]),
            obj("expr", "subquery", {"query": QRY}, ["query"]),
            obj("expr", "cond", {"cond": COND}, ["cond"]),
            obj("expr", "case", {
                "cases": {"type": "array", "minItems": 1, "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"when": COND, "then": EXPR},
                    "required": ["when", "then"]}},
                "else": EXPR}, ["cases"]),
            obj("expr", "window", {
                "func": EXPR,
                "partition_by": {"type": "array", "items": EXPR},
                "order_by": {"type": "array", "items": {"$ref": "#/$defs/orderitem"}},
                "frame": {"type": "object", "properties": {
                    "kind": enum(["ROWS", "RANGE", "GROUPS"]),
                    "start": {"type": "string"}, "start_side": {"type": "string"},
                    "end": {"type": "string"}, "end_side": {"type": "string"}}}},
                ["func"]),
        ]},
        "cond": {"anyOf": [
            obj("cond", "compare", {
                "op": enum(vocab["compare_op"]),
                "left": EXPR, "right": EXPR}, ["op", "left", "right"]),
            obj("cond", "and", {"operands": {
                "type": "array", "minItems": 2, "items": COND}}, ["operands"]),
            obj("cond", "or", {"operands": {
                "type": "array", "minItems": 2, "items": COND}}, ["operands"]),
            obj("cond", "not", {"operand": COND}, ["operand"]),
            obj("cond", "in", {
                "expr": EXPR,
                "values": {"type": "array", "items": EXPR},
                "subquery": QRY,
                "negated": {"type": "boolean"}}, ["expr"]),
            obj("cond", "exists", {
                "subquery": QRY, "negated": {"type": "boolean"}}, ["subquery"]),
            obj("cond", "between", {
                "expr": EXPR, "low": EXPR, "high": EXPR}, ["expr", "low", "high"]),
            obj("cond", "is_null", {
                "expr": EXPR, "negated": {"type": "boolean"}}, ["expr"]),
            obj("cond", "truthy", {"expr": EXPR}, ["expr"]),
        ]},
        "source": {"anyOf": [
            obj("source", "table", {
                "name": ident_tab, "alias": {"type": "string"},
                "quoted": {"type": "boolean"}}, ["name"]),
            obj("source", "subquery", {
                "query": QRY, "alias": {"type": "string"}}, ["query"]),
            obj("source", "join", {
                "join_type": enum(vocab["join_type"]),
                "left": SRC, "right": SRC, "on": COND,
                "using": {"type": "array", "items": ident_col}},
                ["join_type", "left", "right"]),
        ]},
        # SELECT 别名引用。SQLite 允许 ORDER BY/GROUP BY 引用 SELECT 定义的
        # 别名(ORDER BY MonthlyConsumption)，别名由模型自己起，无法预先枚举。
        # 关键设计:只在 order_by/group_by 的**顶层**开这个口子，且要求
        #   · 不带 table 限定(别名从不带表名)
        #   · 不能嵌套(别名不会出现在 func 参数、比较式内部)
        # 这样幻觉的主战场(select / where / join / func 参数)仍是严格封闭的。
        # 实测 A0 的 245 条列幻觉全部发生在严格位置。
        "aliasref": {
            "type": "object", "additionalProperties": False,
            "properties": {"expr": {"const": "column"},
                           "name": {"type": "string"}},
            "required": ["expr", "name"]},
        "orderitem": {
            "type": "object", "additionalProperties": False,
            "properties": {"expr": ORD_EXPR,
                           "dir": enum(vocab["order_dir"]),
                           "nulls": enum(["first", "last"])},
            "required": ["expr", "dir"]},
        "selitem": {
            "type": "object", "additionalProperties": False,
            "properties": {"expr": EXPR, "as": {"type": "string"}},
            "required": ["expr"]},
        "query": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "type": {"const": "query"},
                "with": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"name": {"type": "string"}, "query": QRY,
                                   "recursive": {"type": "boolean"}},
                    "required": ["name", "query"]}},
                "distinct": {"type": "boolean"},
                "select": {"type": "array", "minItems": 1,
                           "items": {"$ref": "#/$defs/selitem"}},
                "from": SRC, "where": COND,
                "group_by": {"type": "array", "items": ORD_EXPR},
                "having": COND,
                "order_by": {"type": "array", "items": {"$ref": "#/$defs/orderitem"}},
                "limit": {"type": "integer"}, "offset": {"type": "integer"},
                "set_op": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "op": enum(vocab["set_op_op"]),
                        "operands": {"type": "array", "minItems": 2, "items": QRY}},
                    "required": ["op", "operands"]}},
            "required": ["type"]},
    }
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$comment": f"IR 约束解码 schema，级别 "
                        f"{('L4(列—表绑定)' if l4 else 'L3(含库标识符)') if idents else 'L2(通用)'}",
            "$ref": "#/$defs/query", "$defs": defs}


# ================================================================ 验证
def validate_irs(schema, recs, db_id=None, limit=0):
    """用 gold IR 反向验证语法。gold 若通不过，说明语法写错了。"""
    try:
        from jsonschema import Draft202012Validator as V
    except ImportError:
        return None, "未安装 jsonschema（pip install jsonschema），跳过验证"
    v = V(schema)
    ok = bad = 0
    errs = []
    for r in recs:
        if db_id and r.get("db_id") != db_id:
            continue
        ir = r.get("ir")
        if not ir:
            continue
        e = list(v.iter_errors(ir))
        if e:
            bad += 1
            if len(errs) < 40:
                errs.append((r.get("id"), r.get("db_id"), _root_cause(e),
                             (r.get("sql") or "")[:150]))
        else:
            ok += 1
        if limit and ok + bad >= limit:
            break
    return (ok, bad, errs), None


def _root_cause(errors):
    """anyOf/oneOf 的顶层报错只会说"不匹配任何分支"，没有信息量。
    必须递归钻到最深的叶子错误，那才是真正的根因。"""
    def deepest(e):
        if e.context:
            return max((deepest(c) for c in e.context),
                       key=lambda x: len(list(x.absolute_path)))
        return e
    leaf = max((deepest(e) for e in errors),
               key=lambda x: len(list(x.absolute_path)))
    path = "/".join(str(x) for x in leaf.absolute_path) or "$"
    msg = leaf.message
    if len(msg) > 130:
        msg = msg[:130] + "…"
    return f"{path} → {msg}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir-schema", help="audit_ir.py --emit-schema 的产物")
    ap.add_argument("--tables", help="tables.json（L3 需要）")
    ap.add_argument("--db-id", help="单个库")
    ap.add_argument("--all", action="store_true", help="tables.json 里全部库")
    ap.add_argument("--level", type=int, choices=[2, 3], default=3)
    ap.add_argument("--l4", action="store_true",
                    help="额外产出 .l4 档:每张表绑定各自的列 enum，"
                         "列归属错(实测 8.22%%)在语法上不可达。"
                         "要求 IR 的 column.table 存真实表名")
    ap.add_argument("--no-aliasref", action="store_true",
                    help="额外产出 .strict 档:关闭 order_by/group_by 的别名引用，"
                         "真幻觉可达严格 0.00%%(生成时别名总可用完整表达式替代)")
    ap.add_argument("--keep-dirty", action="store_true",
                    help="保留 REL/DATEDIFF 等源于 gold 标注错误的取值")
    ap.add_argument("--validate", help="用 cov_*.json 的 gold IR 验证语法")
    ap.add_argument("--out", default="grammars")
    args = ap.parse_args()

    vocab = load_vocab(args.ir_schema, drop_dirty=not args.keep_dirty)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    bar = "=" * 68
    print(f"{bar}\n约束解码语法生成\n{bar}")
    print("闭集词表:")
    total = 0
    for k in ("expr_tag", "cond_tag", "source_tag", "func_name", "compare_op",
              "binop_op", "join_type", "set_op_op", "cast_to", "order_dir"):
        n = len(vocab.get(k, []))
        total += n
        print(f"  {k:<14}{n:>4} 种")
    print(f"  {'合计':<14}{total:>4} 个 token")

    # ---- 决定要生成哪些库 ----
    targets = []
    if args.level == 3:
        if not args.tables:
            ap.error("--level 3 需要 --tables")
        dbs = json.loads(Path(args.tables).read_text(encoding="utf-8"))
        if args.all:
            targets = [d["db_id"] for d in dbs]
        elif args.db_id:
            targets = [args.db_id]
        else:
            ap.error("--level 3 需要 --db-id 或 --all")
    else:
        targets = [None]

    print(f"\n生成 {len(targets)} 份语法 (L{args.level}) → {outdir}/")
    sizes = []
    schemas, schemas_loose = {}, {}
    for db_id in targets:
        idents = load_db_idents(args.tables, db_id) if db_id else None
        gbnf = build_gbnf(vocab, idents)
        js = build_json_schema(vocab, idents, allow_derived=False)
        jl = build_json_schema(vocab, idents, allow_derived=True)
        schemas[db_id] = js
        schemas_loose[db_id] = jl
        stem = db_id or f"generic_L{args.level}"
        (outdir / f"{stem}.gbnf").write_text(gbnf, encoding="utf-8")
        (outdir / f"{stem}.schema.json").write_text(
            json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
        (outdir / f"{stem}.loose.schema.json").write_text(
            json.dumps(jl, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.l4 and idents:
            js4 = build_json_schema(vocab, idents, allow_derived=False,
                                    allow_aliasref=args.no_aliasref is False,
                                    l4=True)
            (outdir / f"{stem}.l4.schema.json").write_text(
                json.dumps(js4, ensure_ascii=False, indent=1), encoding="utf-8")
            schemas[db_id] = js4        # 验证时以 L4 档为准
        if args.no_aliasref:
            js2 = build_json_schema(vocab, idents, allow_derived=False,
                                    allow_aliasref=False)
            (outdir / f"{stem}.strict.schema.json").write_text(
                json.dumps(js2, ensure_ascii=False, indent=1), encoding="utf-8")
        if idents:
            sizes.append((db_id, idents["n_tables"], idents["n_cols"],
                          len(idents["columns"]), len(gbnf)))

    if sizes:
        print(f"\n  {'库':<26}{'表':>4}{'列':>5}{'枚举项':>7}{'语法KB':>9}")
        for db_id, nt, nc, ne, sz in sorted(sizes, key=lambda x: -x[4])[:15]:
            print(f"  {db_id:<26}{nt:>4}{nc:>5}{ne:>7}{sz/1024:>8.1f}K")

    # ---- 用 gold IR 验证 ----
    if args.validate:
        print(f"\n{bar}\n用 gold IR 反向验证语法\n{bar}")
        recs = json.loads(Path(args.validate).read_text(encoding="utf-8"))
        tot_ok = tot_bad = 0
        all_errs = []
        for db_id in targets:
            res, err = validate_irs(schemas[db_id], recs, db_id)
            if err:
                print(f"  {err}")
                break
            ok, bad, errs = res
            tot_ok += ok
            tot_bad += bad
            all_errs.extend(errs)
        else:
            # 宽松档覆盖率，用于确认剩余失败确实只源于派生表
            lo_ok = lo_bad = 0
            for db_id in targets:
                r2, _ = validate_irs(schemas_loose[db_id], recs, db_id)
                if r2:
                    lo_ok += r2[0]
                    lo_bad += r2[1]
            n2 = lo_ok + lo_bad
            print(f"宽松档(allow_derived) 通过率: {lo_ok}/{n2} = "
                  f"{lo_ok/max(n2,1)*100:.2f}%")
            n = tot_ok + tot_bad
            print(f"gold IR 通过率: {tot_ok}/{n} = "
                  f"{tot_ok/max(n,1)*100:.2f}%")
            if tot_bad:
                print("\n⚠ 有 gold IR 通不过语法 —— 是语法写错了，不是 gold 有问题")
                from collections import Counter
                kinds = Counter()
                for _id, _db, cause, _sql in all_errs:
                    key = cause.split("→")[-1].strip()
                    key = re.sub(r"'[^']*'", "'X'", key)[:80]
                    kinds[key] += 1
                print("\n  按根因归类:")
                for k, c in kinds.most_common(10):
                    print(f"    x{c:<4} {k}")
                print("\n  样例:")
                for _id, _db, cause, sql in all_errs[:6]:
                    print(f"    id={_id} db={_db}")
                    print(f"      {cause}")
                    print(f"      SQL: {sql}")
            else:
                print("✓ 全部 gold IR 均符合语法。语法可用于约束解码。")

    print(f"\n{bar}")
    print("接入方式:")
    print("  · xgrammar + transformers（本项目 hf 后端）:")
    print("      import xgrammar as xgr")
    print("      c = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok))")
    print("      g = c.compile_json_schema(open('<db>.schema.json').read())")
    print("      processor = xgr.contrib.hf.LogitsProcessor(g)")
    print("      model.generate(..., logits_processor=[processor])")
    print("  · vLLM: SamplingParams(guided_decoding=GuidedDecodingParams(")
    print("            json=json.load(open('<db>.schema.json'))))")
    print("  · llama.cpp: --grammar-file <db>.gbnf")
    print(bar)


if __name__ == "__main__":
    main()
