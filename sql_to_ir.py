"""
SQL → JSON-IR 逆向转换器  (v2)
================================

用途: 覆盖率评测。把数据集里的 gold SQL 解析(sqlglot)后自动转成 JSON-IR，
统计有多少 SQL 能被 IR 完全结构化表达。

分类口径:
  FULL    - 整棵树全部映射为结构化节点，0 个 raw
  PARTIAL - 主体结构化，个别表达式退化为 raw 逃生舱
  FAIL    - 解析失败 / 存在 IR 无法承载的顶层结构

两类事件分开记账，不要混:
  ctx.raw_events - 真正落到 raw 节点的（决定 FULL/PARTIAL 分类）
  ctx.notes      - 信息性观测（未知函数名等），不影响分类，
                   但决定"IR 能否宣称闭集 / 能否做约束解码"

v2 相对 v1 的修复（全部是 v1 会静默改变语义、且执行等价测不出来的）:
  [FIX-1] exp.Is 只在右侧为 NULL 时转 is_null。v1 把 `a IS NOT 5` 的右操作数
          直接丢弃，变成 `NOT (a IS NULL)`。
          注: sqlglot 中 `x IS NOT y` 的树形是 Not(Is(x,y))，
          v1 的 `isinstance(node.right, exp.Not)` 判定永远不成立。
  [FIX-2] ORDER BY 的 NULLS FIRST/LAST 修饰符不再丢失。v1 只读 desc，
          `ASC NULLS LAST` 被静默降级为 `ASC`；由于执行等价是多重集比较，
          这个丢失永远检测不到。
  [FIX-3] UNION 拍平时校验 distinct 一致性。v1 用 `type(n)==type(node)` 判定，
          `A UNION ALL B UNION C` 会被拍平成全 UNION，静默去重。
  [FIX-4] JOIN 缺 ON 时构造的 raw 条件现在写入 raw_events。v1 直接构造
          {"cond":"raw"} 而不记账，导致该样本仍被判为 FULL。
  [FIX-5] window frame 由 SQL 文本透传改为结构化 dict（v1 的 frame 本质是 raw）。
  [FIX-6] 集合运算补上 offset；子查询数据源不再无条件注入 "sub" 别名。
  [NEW]   函数名白名单核对，未知函数写入 notes，用于闭集论证。

v4 的修复:
  [FIX-14] [L4] 裸列归属不再越过含 CTE 引用或派生表的作用域。v3 会把派生子查询里
          的裸列错归到外层同名列(BIRD dev 1011、train 9183)，编译输出引用越出
          作用域的别名；AST 往返判据剥列限定符，测不出来。

v5 的修复:
  [FIX-17] SQLite 双引号回退。Spider gold 约 20% 用双引号包字符串值
          (`country = "France"`)，SQLite 解析不到同名列时把它当字符串。sqlglot
          不看模式，一律解析为列；v4 原样保留为 quoted 列节点，编译回 SQLite
          仍是双引号、执行正确，但 (a) 训练语料里取值被写成列节点，模型学会
          "把字符串写成列"，L4 约束下只能补出真实列名(论文 5.3 节)；(b) 编译到
          其他方言时它是标识符，语义错误。现在按模式消解：以双引号出现、不带
          表限定、既不是库中任何列名也不是本语句定义的别名的标识符，转为字符串
          字面量。规则与 eval_harness --sqlite-dq、govern_bench_rw.
          repair_quoted_literals 相同(另排除别名，更保守)。只在传入 schema 且
          dialect=sqlite 时生效；sqlite_dq=False 复现 v4 行为。
"""
from typing import Any, Dict, List, Optional

import sqlglot
from sqlglot import exp


# ---------------------------------------------------------------- 已知函数集
# 这不是限制，只是核对表：不在表里的函数会记入 ctx.notes，
# 便于统计"IR 的函数槽位实际需要多大的闭集"。
KNOWN_FUNCS = {
    # 聚合
    "COUNT", "SUM", "AVG", "MIN", "MAX", "TOTAL", "GROUP_CONCAT",
    # 数值
    "ABS", "ROUND", "CEIL", "CEILING", "FLOOR", "MOD", "POWER", "SQRT", "SIGN",
    # 字符串
    "LENGTH", "LOWER", "UPPER", "TRIM", "LTRIM", "RTRIM", "SUBSTR", "SUBSTRING",
    "REPLACE", "INSTR", "PRINTF", "FORMAT", "CONCAT", "HEX", "QUOTE",
    # 日期
    "DATE", "TIME", "DATETIME", "JULIANDAY", "STRFTIME", "UNIXEPOCH",
    # 条件 / 空值
    "COALESCE", "IFNULL", "NULLIF", "IIF",
    # 窗口
    "ROW_NUMBER", "RANK", "DENSE_RANK", "NTILE", "LAG", "LEAD",
    "FIRST_VALUE", "LAST_VALUE", "NTH_VALUE", "PERCENT_RANK", "CUME_DIST",
    # 字符串/日期(BIRD train 中出现)
    "REPLACE", "TIMESTAMPDIFF",
    # 类型
    "TYPEOF",
    # SQL 关键字常量(语法上不是函数，编译时不带括号)
    "CURRENT_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME",
}


class ConvertContext:
    """转换上下文。

    [L4] scopes 是作用域栈,每层记录该查询的 别名→(真实表名, 第几次出现)。
    用于把 column.table 里的别名解析回真实表名 —— 这是让"列归属"可以被
    语法层约束的前提:只有存真实表名,才能给每张表绑定各自的列 enum。

    别名是模型自己起的(T1/T2/s/sch...),无法预先枚举,所以原设计里
    column.table 只能放开为任意字符串,归属错(8.22%)无法在语法层消除。
    """

    def __init__(self, schema: Optional[Dict[str, List[str]]] = None):
        self.raw_events: List[Dict[str, str]] = []   # 真 raw，影响 FULL/PARTIAL
        self.notes: List[Dict[str, str]] = []        # 信息性，不影响分类
        # {表名小写: [列名小写]}，用于解析无表限定的列。可为 None(降级)
        self.schema = schema
        self.scopes: List[Dict[str, tuple]] = []     # 别名 → (真实表名, occ)
        # [FIX-14] 与 scopes 平行：该层 FROM 里是否有列未知的数据源(CTE 引用、派生表)
        self.opaque: List[bool] = []
        # [FIX-17] 按 SQLite 双引号回退应视为字符串的标识符(小写)，见 sqlite_dq_string_names
        self.dq_strings: set = set()

    # ---- 作用域管理 ----
    def push_scope(self):
        self.scopes.append({})
        self.opaque.append(False)

    def pop_scope(self):
        self.scopes.pop()
        self.opaque.pop()

    def mark_opaque(self):
        if self.opaque:
            self.opaque[-1] = True

    def bind(self, alias: str, table: str, occ: int):
        if self.scopes:
            self.scopes[-1][alias.lower()] = (table, occ)
            # 表名本身也可作限定符使用(未起别名时)
            self.scopes[-1].setdefault(table.lower(), (table, occ))

    def resolve_alias(self, ref: str):
        """别名 → (真实表名, occ)。从内层作用域向外找。"""
        for sc in reversed(self.scopes):
            if ref.lower() in sc:
                return sc[ref.lower()]
        return None

    def resolve_bare_column(self, col: str):
        """无表限定的列 → (真实表名, occ)。
        gold SQL 能在 SQLite 上执行,说明这类列在 FROM 范围内无歧义,
        因此查 schema 即可唯一确定归属。

        [FIX-14] v3 在本层找不到候选时一律向外层找。若本层 FROM 里有 CTE 引用
        或派生表，裸列多半来自它们(其列不在 schema 中)，向外找会把列错归到
        外层的同名列上(BIRD dev 1011、train 9183：派生子查询里的 driverId /
        customer_id 被归到外层别名 T2 / T1，输出 SQL 引用越出作用域的别名，
        执行报错)。AST 往返判据剥掉列限定符，看不出这类错误。现在遇到这种
        作用域即停止，不作归属。"""
        if not self.schema or not self.scopes:
            return None
        cand = []
        seen = set()
        for sc, opq in zip(reversed(self.scopes), reversed(self.opaque)):
            for tbl, occ in sc.values():
                key = (tbl.lower(), occ)
                if key in seen:
                    continue
                seen.add(key)
                cols = self.schema.get(tbl.lower())
                if cols and col.lower() in cols:
                    cand.append((tbl, occ))
            if cand:
                break            # 内层命中就不再往外找
            if opq:
                return None      # [FIX-14] 本层有列未知的数据源，不越层归属
        return cand[0] if len(cand) == 1 else None

    def raw_expr(self, node: exp.Expression, kind: str) -> Dict[str, Any]:
        frag = node.sql(dialect="sqlite")
        self.raw_events.append({"kind": kind, "fragment": frag[:120]})
        return {"expr": "raw", "sql": frag}

    def raw_cond(self, node: exp.Expression, kind: str) -> Dict[str, Any]:
        frag = node.sql(dialect="sqlite")
        self.raw_events.append({"kind": kind, "fragment": frag[:120]})
        return {"cond": "raw", "sql": frag}

    def raw_literal(self, kind: str, sql_text: str,
                    layer: str = "cond") -> Dict[str, Any]:
        """没有对应 AST 节点、由转换器凭空构造的 raw（如 JOIN 缺 ON 时的 1=1）。
        [FIX-4] v1 这里不记账，是覆盖率统计的漏洞。"""
        self.raw_events.append({"kind": kind, "fragment": sql_text[:120]})
        return {layer: "raw", "sql": sql_text}

    def note(self, kind: str, detail: str) -> None:
        self.notes.append({"kind": kind, "detail": detail[:120]})


# ---------------------------------------------------------------- 表达式
AGG_FUNCS = {exp.Count: "COUNT", exp.Sum: "SUM", exp.Avg: "AVG",
             exp.Min: "MIN", exp.Max: "MAX"}
BINOP_MAP = {exp.Add: "+", exp.Sub: "-", exp.Mul: "*", exp.Div: "/",
             exp.DPipe: "||"}
CMP_MAP = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=",
           exp.LT: "<", exp.LTE: "<=", exp.Like: "LIKE", exp.ILike: "ILIKE"}


def _mk_func(name: str, args: List[Dict[str, Any]], ctx: ConvertContext,
             **extra) -> Dict[str, Any]:
    """统一的 func 节点构造口，顺便核对函数名白名单。"""
    name = name.upper()
    if name not in KNOWN_FUNCS:
        ctx.note("unknown_func", name)
    d: Dict[str, Any] = {"expr": "func", "name": name, "args": args}
    d.update(extra)
    return d


def conv_expr(node: exp.Expression, ctx: ConvertContext) -> Dict[str, Any]:
    if isinstance(node, exp.Alias):          # 别名在 select 项层处理，这里穿透
        return conv_expr(node.this, ctx)
    if isinstance(node, exp.Paren):
        return conv_expr(node.this, ctx)
    if isinstance(node, exp.Column):
        # [FIX-17] SQLite 双引号回退：这是字符串值，不是列引用
        if is_sqlite_dq_string(node, ctx.dq_strings):
            return {"expr": "literal", "value": node.name}
        d: Dict[str, Any] = {"expr": "column", "name": node.name}
        # 保真标记必须先设:下面的归属解析要用它判断这是不是"伪列"
        # (Spider gold 用双引号包字符串值，依赖 SQLite 的降级容错;
        #  BIRD 有 `order` 这类保留字表/列名)
        if isinstance(node.this, exp.Identifier) and node.this.args.get("quoted"):
            d["quoted"] = True
        # [L4] table 存**真实表名**而非别名。别名由编译器在输出时重新生成。
        # occ 只在自连接(同一 FROM 里同表出现多次)时出现 —— 实测 BIRD dev
        # 仅 5/1534 = 0.33%,不污染主路径。
        if node.table:
            hit = ctx.resolve_alias(node.table)
            if hit:
                d["table"], occ = hit[0], hit[1]
                if occ > 0:
                    d["occ"] = occ
            else:
                # 解析不到(CTE 名、子查询别名等) —— 原样保留并记账
                d["table"] = node.table
                ctx.note("unresolved_table_ref", node.table)
            tbl_ident = node.args.get("table")
            if isinstance(tbl_ident, exp.Identifier) and tbl_ident.args.get("quoted"):
                d["table_quoted"] = True
        elif not d.get("quoted"):
            # 带引号的裸标识符不做归属解析。SQL 标准里双引号是**标识符引用**，
            # 所以 sqlglot 把 Spider gold 常见的 `WHERE state = "texas"` 解析成
            # Column 而非 Literal(该写法依赖 SQLite 对未知标识符的降级容错)。
            # 这类"伪列"不是真实列引用:Spider train 上有 628 种/1945 次，
            # 全是 texas / "H. V. Jagadish" / "Los Angeles" 这样的字面量。
            # 给它们解析表归属既无意义，又会淹没真正未解析的派生列。
            # IR 保留 quoted:true，编译回去仍是双引号，语义不变。
            # [FIX-17] 传入 schema 时这类伪列已在上面转为字面量；走到这里的
            # 带引号裸列是 schema 不可用、或名字与库中列名/别名重合的情况。
            hit = ctx.resolve_bare_column(node.name)
            if hit:
                d["table"] = hit[0]
                if hit[1] > 0:
                    d["occ"] = hit[1]
            else:
                ctx.note("unresolved_bare_column", node.name)
        return d
    if isinstance(node, exp.Star):
        return {"expr": "star"}
    if isinstance(node, exp.Literal):
        if node.is_string:
            return {"expr": "literal", "value": node.this}
        txt = node.this
        try:
            v: Any = int(txt)
        except ValueError:
            try:
                v = float(txt)
            except ValueError:
                v = txt
        return {"expr": "literal", "value": v}
    if isinstance(node, exp.Null):
        return {"expr": "literal", "value": None}
    if isinstance(node, exp.Boolean):
        return {"expr": "literal", "value": bool(node.this)}
    if isinstance(node, exp.Neg):
        inner = conv_expr(node.this, ctx)
        if inner.get("expr") == "literal" and isinstance(inner.get("value"), (int, float)):
            inner["value"] = -inner["value"]
            return inner
        # v1 改写成 (-1 * x)：语义等价但会造成 AST 差异，且丢失了原始形态
        return {"expr": "neg", "operand": inner}

    # 布尔条件作表达式 (SQLite 惯用法: SUM(cond) 真=1假=0)
    # 注意: And/Or 在 sqlglot 中同时是 Func 子类, 必须在通用 Func 之前拦截
    if isinstance(node, (exp.Connector, exp.Predicate, exp.Not)):
        return {"expr": "cond", "cond": conv_cond(node, ctx)}

    # 窗口
    if isinstance(node, exp.Window):
        func = conv_expr(node.this, ctx)
        w: Dict[str, Any] = {"expr": "window", "func": func}
        if node.args.get("partition_by"):
            w["partition_by"] = [conv_expr(p, ctx) for p in node.args["partition_by"]]
        order = node.args.get("order")
        if order:
            w["order_by"] = [_conv_ordered(o, ctx) for o in order.expressions]
        spec = node.args.get("spec")
        if spec is not None:
            w["frame"] = _conv_window_spec(spec)   # [FIX-5] 结构化，不再透传 SQL
        return w

    # ---- 特殊结构必须在通用 Func 之前检查(Case/If 是 Func 子类) ----
    if isinstance(node, exp.Case):
        # [FIX-9] 简单 CASE (CASE x WHEN v THEN r) 的操作数在 args["this"] 里。
        # v2 只读 ifs/default，把操作数整个丢掉，`CASE grade WHEN 'a' THEN 4`
        # 变成 `CASE WHEN 'a' THEN 4` —— 静默语义错误，且多重集执行比较可能测不出。
        # 规范形只保留 searched CASE，简单 CASE 按标准语义展开为 x = v。
        operand = node.args.get("this")
        cases = []
        for w_ in node.args.get("ifs", []):
            if operand is not None:
                when_ir = {"cond": "compare", "op": "=",
                           "left": conv_expr(operand, ctx),
                           "right": conv_expr(w_.this, ctx)}
            else:
                when_ir = conv_cond(w_.this, ctx)
            cases.append({"when": when_ir, "then": conv_expr(w_.args["true"], ctx)})
        d = {"expr": "case", "cases": cases}
        if node.args.get("default") is not None:
            d["else"] = conv_expr(node.args["default"], ctx)
        return d
    if isinstance(node, exp.If):  # SQLite IIF / IF
        return {"expr": "case",
                "cases": [{"when": conv_cond(node.this, ctx),
                           "then": conv_expr(node.args["true"], ctx)}],
                **({"else": conv_expr(node.args["false"], ctx)}
                   if node.args.get("false") is not None else {})}
    if isinstance(node, exp.Cast):
        return {"expr": "cast", "to": node.to.sql(dialect="sqlite").upper(),
                "operand": conv_expr(node.this, ctx)}
    if isinstance(node, (exp.Subquery, exp.Select)):
        inner = node.this if isinstance(node, exp.Subquery) else node
        return {"expr": "subquery", "query": conv_query(inner, ctx)}

    # 聚合与普通函数
    for klass, name in AGG_FUNCS.items():
        if isinstance(node, klass):
            extra: Dict[str, Any] = {}
            # DISTINCT 必须先判, 否则 conv_expr(Distinct) 会误记 raw 事件
            if isinstance(node.this, exp.Distinct):
                extra["distinct"] = True
                args = [conv_expr(e, ctx) for e in node.this.expressions]
            elif isinstance(node.this, exp.Star):
                args = [{"expr": "star"}]
            elif node.this is None:
                args = []
            else:
                args = [conv_expr(node.this, ctx)]
                # [FIX-12] SQLite 的 MAX(a,b)/MIN(a,b) 是二元标量函数，
                # 第二个及以后的参数在 args["expressions"] 里。v2 只取 this，
                # 静默丢参 —— BIRD train id=2752 就死在这。
                for extra_arg in (node.args.get("expressions") or []):
                    args.append(conv_expr(extra_arg, ctx))
            if node.args.get("distinct"):
                extra["distinct"] = True
            return _mk_func(name, args, ctx, **extra)

    if isinstance(node, exp.Anonymous):
        return _mk_func(node.name, [conv_expr(a, ctx) for a in node.expressions], ctx)

    # 高频多参函数显式处理(通用分支的安全网会误伤它们)
    if isinstance(node, exp.Substring):
        args = [conv_expr(node.this, ctx)]
        if node.args.get("start") is not None:
            args.append(conv_expr(node.args["start"], ctx))
        if node.args.get("length") is not None:
            args.append(conv_expr(node.args["length"], ctx))
        return _mk_func("SUBSTR", args, ctx)
    if isinstance(node, exp.StrPosition):
        return _mk_func("INSTR", [conv_expr(node.this, ctx),
                                  conv_expr(node.args["substr"], ctx)], ctx)
    if isinstance(node, exp.Round):
        args = [conv_expr(node.this, ctx)]
        if node.args.get("decimals") is not None:
            args.append(conv_expr(node.args["decimals"], ctx))
        return _mk_func("ROUND", args, ctx)
    if isinstance(node, exp.TimeToStr):
        # sqlite STRFTIME('%Y', col): this 可能被包在 TsOrDsToTimestamp 里
        inner = node.this
        while isinstance(inner, (exp.TsOrDsToTimestamp, exp.TsOrDsToDate, exp.Cast)) \
                and not isinstance(inner, exp.Column):
            nxt = inner.this
            if not isinstance(nxt, exp.Expression):
                break
            inner = nxt
        return _mk_func("STRFTIME", [conv_expr(node.args["format"], ctx),
                                     conv_expr(inner, ctx)], ctx)

    if isinstance(node, exp.Var):
        # 关键字型参数(如 TIMESTAMPDIFF 的 YEAR)，编译时裸写不加引号。
        # 保留原始大小写，否则往返 AST 会因大小写变化而不一致。
        return {"expr": "keyword", "name": node.name}

    if isinstance(node, exp.Func):
        # [FIX-7] 按 sqlglot 声明的 arg_types 顺序收集全部参数。
        # v2 只取 this/expression/expressions 三个键，遇到 REPLACE 的 replacement、
        # TIMESTAMPDIFF 的 unit、DATE 的 zone 就整体降级 raw —— 这是 BIRD train 上
        # 157 个 raw 节点里 139 个的成因，属转换器缺陷而非 IR 表达力不足。
        args = []
        for key in node.arg_types:          # dict 保序 = 参数声明顺序
            v = node.args.get(key)
            if v is None:
                continue
            if isinstance(v, list):
                args.extend(conv_expr(a, ctx) for a in v)
            elif isinstance(v, exp.Expression):
                args.append(conv_expr(v, ctx))
            else:
                # 非表达式的裸标量参数，无法结构化承载
                return ctx.raw_expr(node, f"func:{node.sql_name().lower()}")
        return _mk_func(node.sql_name(), args, ctx)

    # 算术
    for klass, op in BINOP_MAP.items():
        if isinstance(node, klass):
            return {"expr": "binop", "op": op,
                    "left": conv_expr(node.left, ctx),
                    "right": conv_expr(node.right, ctx)}

    return ctx.raw_expr(node, f"expr:{type(node).__name__}")


def _conv_window_spec(spec: exp.Expression) -> Dict[str, Any]:
    """[FIX-5] WindowSpec 的各字段在 sqlglot 里都是纯字符串，可以直接结构化。
    v1 用 spec.sql() 整段透传，那是一个不记账的 raw 通道。"""
    a = spec.args
    d: Dict[str, Any] = {"kind": str(a.get("kind") or "ROWS").upper()}
    for key in ("start", "start_side", "end", "end_side", "exclude"):
        v = a.get(key)
        if v is None:
            continue
        d[key] = v.sql(dialect="sqlite").upper() if isinstance(v, exp.Expression) \
            else str(v).upper()
    return d


def _conv_ordered(o: exp.Ordered, ctx: ConvertContext) -> Dict[str, Any]:
    """[FIX-2] 保留 NULLS FIRST/LAST。
    只在偏离方言默认值时显式写出（SQLite: ASC→NULLS FIRST, DESC→NULLS LAST），
    这样既不丢语义，也不会给每条 ORDER BY 都塞冗余字段。"""
    desc = bool(o.args.get("desc"))
    d: Dict[str, Any] = {"expr": conv_expr(o.this, ctx),
                         "dir": "desc" if desc else "asc"}
    nf = o.args.get("nulls_first")
    if nf is not None:
        default_nf = not desc          # ASC 默认 NULLS FIRST，DESC 默认 NULLS LAST
        if bool(nf) != default_nf:
            d["nulls"] = "first" if nf else "last"
    return d


# ---------------------------------------------------------------- 条件
def conv_cond(node: exp.Expression, ctx: ConvertContext) -> Dict[str, Any]:
    if isinstance(node, exp.Paren):
        return conv_cond(node.this, ctx)
    if isinstance(node, exp.And):
        return {"cond": "and", "operands": _flatten_bool(node, exp.And, ctx)}
    if isinstance(node, exp.Or):
        return {"cond": "or", "operands": _flatten_bool(node, exp.Or, ctx)}
    if isinstance(node, exp.Not):
        inner = node.this
        if isinstance(inner, exp.Exists):
            c = conv_cond(inner, ctx); c["negated"] = True; return c
        if isinstance(inner, exp.In):
            c = conv_cond(inner, ctx); c["negated"] = True; return c
        if isinstance(inner, exp.Is):
            # [FIX-1] `x IS NOT y` 在 sqlglot 里是 Not(Is(x, y))，不是 Is(x, Not(y))
            return _conv_is(inner, ctx, negated=True)
        return {"cond": "not", "operand": conv_cond(inner, ctx)}
    for klass, op in CMP_MAP.items():
        if isinstance(node, klass):
            # [FIX-13] sqlglot 把 `NOT LIKE` 解析成 Like 节点 + negate=True 属性，
            # 而不是 Not(Like(...))。只读 CMP_MAP 会把否定整个吞掉 ——
            # `language NOT LIKE '%X%'` 变成 `language LIKE '%X%'`，语义完全相反，
            # 而且 SQL 合法、执行成功。BIRD dev id=529 就死在这。
            d = {"cond": "compare", "op": op,
                 "left": conv_expr(node.left, ctx),
                 "right": conv_expr(node.right, ctx)}
            if node.args.get("negate"):
                return {"cond": "not", "operand": d}
            return d
    if isinstance(node, exp.In):
        d: Dict[str, Any] = {"cond": "in", "expr": conv_expr(node.this, ctx)}
        if node.args.get("query"):
            q = node.args["query"]
            d["subquery"] = conv_query(q.this if isinstance(q, exp.Subquery) else q, ctx)
        else:
            d["values"] = [conv_expr(e, ctx) for e in node.expressions]
        return d
    if isinstance(node, exp.Exists):
        sub = node.this
        if isinstance(sub, exp.Subquery):
            sub = sub.this
        return {"cond": "exists", "subquery": conv_query(sub, ctx)}
    if isinstance(node, exp.Between):
        return {"cond": "between", "expr": conv_expr(node.this, ctx),
                "low": conv_expr(node.args["low"], ctx),
                "high": conv_expr(node.args["high"], ctx)}
    if isinstance(node, exp.Is):
        return _conv_is(node, ctx, negated=False)
    # [FIX-8] 任意表达式都可以直接作条件(SQLite: 非 0 非 NULL 为真)。
    # v2 的 truthy 只接受 Literal/Boolean/Column，导致
    # `HAVING COUNT(x)` / `WHERE a/b` / `WHERE (SELECT ...)` 全部降级 raw —— 
    # 这是 BIRD train 上另外 18 个 raw 节点的成因。
    # 若内层表达式本身无法结构化，conv_expr 会自行记账 raw，此处不重复计数。
    return {"cond": "truthy", "expr": conv_expr(node, ctx)}


def _conv_is(node: exp.Is, ctx: ConvertContext, negated: bool) -> Dict[str, Any]:
    """[FIX-1] 只有右侧确实是 NULL 才是 is_null；
    `a IS 5` / `a IS NOT 5`(SQLite 的 null-safe 比较) 走 compare，右操作数不能丢。
    v1 无条件当成 is_null，把右操作数吞掉，是静默语义错误。"""
    if isinstance(node.right, exp.Null):
        d: Dict[str, Any] = {"cond": "is_null", "expr": conv_expr(node.left, ctx)}
        if negated:
            d["negated"] = True
        return d
    return {"cond": "compare", "op": "IS NOT" if negated else "IS",
            "left": conv_expr(node.left, ctx),
            "right": conv_expr(node.right, ctx)}


def _flatten_bool(node, klass, ctx) -> List[Dict[str, Any]]:
    """[FIX-10] 必须先剥掉 Paren 再判同类。
    v2 直接 isinstance(side, klass)，而 `(A AND B) AND C` 里 side 是
    Paren(And(...)) 而非 And，判定失败 → 产出 and(and(A,B), C) 这种非规范形。
    语义不变，但破坏了"规范形唯一"，会伤害约束解码与结构化评测。"""
    ops = []
    for side in (node.left, node.right):
        while isinstance(side, exp.Paren):
            side = side.this
        if isinstance(side, klass):
            ops.extend(_flatten_bool(side, klass, ctx))
        else:
            ops.append(conv_cond(side, ctx))
    return ops


# ---------------------------------------------------------------- 数据源
def conv_source(select: exp.Select, ctx: ConvertContext) -> Optional[Dict[str, Any]]:
    # sqlglot >=30 用 "from_" 作键名, 旧版用 "from" —— 两者兼容
    from_ = select.args.get("from_") or select.args.get("from")
    if from_ is None:
        return None
    base = _conv_table_like(from_.this, ctx)
    joins = select.args.get("joins") or []
    cur = base
    for j in joins:
        right = _conv_table_like(j.this, ctx)
        side = (j.args.get("side") or "").upper()
        kind = (j.args.get("kind") or "").upper()
        on = j.args.get("on")
        using = j.args.get("using")
        jt = {"LEFT": "left", "RIGHT": "right", "FULL": "full"}.get(side, "inner")

        # [FIX-11] USING (col) 在 sqlglot 里存在 args["using"] 而非 args["on"]。
        # v2 只看 on，导致 `A INNER JOIN B USING (x)` 落进下面的 cross 分支 ——
        # INNER JOIN 变成笛卡尔积，是本项目最严重的一个静默语义错误
        # (BIRD train 16 条 FAIL 里有 15 条是它)。
        # 不展开成 ON 的原因: USING 的列可能属于连接树里更早的表(见 works_cycles
        # id=7127)，正确解析需要 schema。保留 using 字段既保真又是结构化的。
        if using:
            cur = {"source": "join", "join_type": jt, "left": cur, "right": right,
                   "using": [u.name if isinstance(u, exp.Expression) else str(u)
                             for u in using]}
            continue

        if kind == "CROSS" or (on is None and not side):
            # 逗号连接 / 显式 CROSS JOIN：语义上等价，不是 raw
            cur = {"source": "join", "join_type": "cross",
                   "left": cur, "right": right}
            continue
        if on is not None:
            on_ir = conv_cond(on, ctx)
        else:
            # [FIX-4] v1 在这里直接构造 raw 而不记账，导致样本仍被判 FULL
            on_ir = ctx.raw_literal("join:missing_on", "1=1", layer="cond")
        cur = {"source": "join", "join_type": jt, "left": cur, "right": right,
               "on": on_ir}
    return cur


def _conv_table_like(node: exp.Expression, ctx: ConvertContext) -> Dict[str, Any]:
    if isinstance(node, exp.Table):
        d: Dict[str, Any] = {"source": "table", "name": node.name}
        if isinstance(node.this, exp.Identifier) and node.this.args.get("quoted"):
            d["quoted"] = True
        if node.alias:
            d["alias"] = node.alias
        return d
    if isinstance(node, exp.Subquery):
        # [FIX-6] 不再无条件注入 "sub" 别名，避免与 gold 产生无谓的 AST 差异
        d = {"source": "subquery", "query": conv_query(node.this, ctx)}
        if node.alias:
            d["alias"] = node.alias
        return d
    frag = node.sql(dialect="sqlite")
    ctx.raw_events.append({"kind": f"source:{type(node).__name__}",
                           "fragment": frag[:120]})
    return {"source": "raw", "sql": frag}


# ---------------------------------------------------------------- 查询
SET_OP_NAME = {"Union": "union", "Intersect": "intersect", "Except": "except"}


def _is_distinct_setop(n: exp.Expression) -> bool:
    return bool(n.args.get("distinct", True))


def conv_query(node: exp.Expression, ctx: ConvertContext) -> Dict[str, Any]:
    # 集合运算
    if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
        base = SET_OP_NAME[type(node).__name__]
        distinct = _is_distinct_setop(node)
        op = "union_all" if (base == "union" and not distinct) else base

        operands: List[Dict[str, Any]] = []

        def collect(n: exp.Expression) -> None:
            # [FIX-3] 只有同类型 *且* distinct 语义相同才可拍平。
            # v1 只判 type，会把 `A UNION ALL B UNION C` 拍成全 UNION（静默去重）。
            if type(n) is type(node) and _is_distinct_setop(n) == distinct:
                collect(n.left)
                collect(n.right)
            else:
                operands.append(conv_query(n, ctx))

        collect(node)
        q: Dict[str, Any] = {"type": "query",
                             "set_op": {"op": op, "operands": operands}}
        if node.args.get("order"):
            q["order_by"] = [_conv_ordered(o, ctx)
                             for o in node.args["order"].expressions]
        if node.args.get("limit") is not None:
            q["limit"] = _int_val(node.args["limit"])
        if node.args.get("offset") is not None:      # [FIX-6]
            q["offset"] = _int_val(node.args["offset"])
        return q

    if not isinstance(node, exp.Select):
        raise ValueError(f"不支持的顶层节点: {type(node).__name__}")

    # [L4] 进入新作用域，并**先**登记 FROM 里的别名 —— SELECT/WHERE 里的
    # 列引用要靠这个映射把别名解析回真实表名，所以必须先扫 FROM。
    ctx.push_scope()
    _register_from_aliases(node, ctx)
    try:
        return _conv_select_body(node, ctx)
    finally:
        ctx.pop_scope()


def _register_from_aliases(select: exp.Select, ctx: ConvertContext) -> None:
    """扫描 FROM/JOIN，把 别名→(真实表名, occ) 登记进当前作用域。

    occ 是同一张表在这个 FROM 里的第几次出现(从 0 开始)。只有自连接
    才会 >0 —— 实测 BIRD dev 仅 0.33%。
    子查询不下钻:那是独立作用域，由它自己的 conv_query 处理。
    """
    from_ = select.args.get("from_") or select.args.get("from")
    if from_ is None:
        return
    seen: Dict[str, int] = {}

    def visit(n):
        if isinstance(n, exp.Table):
            name = n.name
            occ = seen.get(name.lower(), 0)
            seen[name.lower()] = occ + 1
            ctx.bind(n.alias or name, name, occ)
            if ctx.schema and name.lower() not in ctx.schema:
                ctx.mark_opaque()        # [FIX-14] CTE 引用：列不在 schema 中
        elif isinstance(n, exp.Subquery):
            # 子查询别名指向派生表，无法映射到真实表 —— 原样绑定
            if n.alias:
                ctx.bind(n.alias, n.alias, 0)
            ctx.mark_opaque()            # [FIX-14] 派生表(有无别名都算)
        else:
            ctx.mark_opaque()

    visit(from_.this)
    for j in select.args.get("joins") or []:
        visit(j.this)


def _conv_select_body(node: exp.Select, ctx: ConvertContext) -> Dict[str, Any]:
    q: Dict[str, Any] = {"type": "query"}

    # CTE (sqlglot >=30 用 "with_" 键名)
    with_node = node.args.get("with_") or node.args.get("with")
    if with_node:
        q["with"] = [{"name": cte.alias,
                      "query": conv_query(cte.this, ctx),
                      **({"recursive": True} if with_node.args.get("recursive") else {})}
                     for cte in with_node.expressions]

    if node.args.get("distinct"):
        q["distinct"] = True

    q["select"] = []
    for item in node.expressions:
        if isinstance(item, exp.Alias):
            q["select"].append({"expr": conv_expr(item.this, ctx), "as": item.alias})
        else:
            q["select"].append({"expr": conv_expr(item, ctx)})

    src = conv_source(node, ctx)
    if src:
        q["from"] = src
    if node.args.get("where"):
        q["where"] = conv_cond(node.args["where"].this, ctx)
    if node.args.get("group"):
        q["group_by"] = [conv_expr(e, ctx) for e in node.args["group"].expressions]
    if node.args.get("having"):
        q["having"] = conv_cond(node.args["having"].this, ctx)
    if node.args.get("order"):
        q["order_by"] = [_conv_ordered(o, ctx) for o in node.args["order"].expressions]
    if node.args.get("limit") is not None:
        q["limit"] = _int_val(node.args["limit"])
    if node.args.get("offset") is not None:
        q["offset"] = _int_val(node.args["offset"])
    return q


def _int_val(node) -> Optional[int]:
    """Limit / Offset 节点取整数值，兼容不同 sqlglot 版本的字段位置。"""
    for getter in (lambda n: n.expression.this,
                   lambda n: n.this.this,
                   lambda n: n.this):
        try:
            return int(getter(node))
        except Exception:
            continue
    return None


# ---------------------------------------------------------------- SQLite 双引号回退
def quoted_ident_names(sql: str, dialect: str = "sqlite"):
    """[FIX-17] 原文中带引号的标识符(小写)，按引号字符分两组：
    (以双引号出现的, 以反引号或方括号出现的)。sqlglot 的 Identifier 只记
    quoted，不区分 "x"、`x`、[x]，所以回到词法单元看引号字符。"""
    from sqlglot.dialects.dialect import Dialect
    from sqlglot.tokens import TokenType
    dq, other = set(), set()
    for tok in Dialect.get_or_raise(dialect).tokenize(sql):
        if tok.token_type == TokenType.IDENTIFIER:
            (dq if sql[tok.start] == '"' else other).add(tok.text.lower())
    return dq, other


def sqlite_dq_string_names(sql: str, tree: exp.Expression,
                           schema: Optional[Dict[str, List[str]]],
                           dialect: str = "sqlite", extra_known=()) -> set:
    """[FIX-17] 返回本语句中应按 SQLite 双引号回退视为字符串的标识符(小写)。

    条件(同时满足):
      · 在原文中以双引号出现，且同名标识符没有以反引号或方括号出现
        (回退只对双引号成立；反引号/方括号必是标识符)。
      · 不是库中任何表的列名(大小写不敏感，同 SQLite 标识符规则)。
      · 不是本语句定义的任何别名(SELECT 别名、CTE/派生表的列名表)。
      · 不在 extra_known 中。AST 往返对比时传入另一侧以反引号/方括号出现的
        名字：tables.json 偶有漏列(BIRD train app_store 的 `Last Updated`)，
        gold 写反引号、编译器输出双引号，只看模式会把编译侧误判为字符串。
    是否带表限定由调用方按节点判断(带限定的永远是列)。
    schema 为空或非 SQLite 方言时返回空集，即不做消解。"""
    if not schema or dialect != "sqlite":
        return set()
    dq, other = quoted_ident_names(sql, dialect)
    if not dq:
        return set()
    known = {c.lower() for cols in schema.values() for c in cols}
    known.update(n.lower() for n in extra_known)
    for a in tree.find_all(exp.Alias):
        if a.alias:
            known.add(a.alias.lower())
    for ta in tree.find_all(exp.TableAlias):
        for c in ta.args.get("columns") or []:
            known.add(c.name.lower())
    return dq - other - known


def is_sqlite_dq_string(node: exp.Expression, dq_strings: set) -> bool:
    """[FIX-17] 该 Column 节点是否按 SQLite 双引号回退应为字符串。"""
    return (bool(dq_strings) and isinstance(node, exp.Column) and not node.table
            and isinstance(node.this, exp.Identifier)
            and bool(node.this.args.get("quoted"))
            and node.name.lower() in dq_strings)


# ---------------------------------------------------------------- 对外主函数
def schema_from_tables(db) -> Dict[str, List[str]]:
    """tables.json 的一个库 → {表名小写: [列名小写]}，供无表限定的列解析用。"""
    tl = db["table_names_original"]
    out: Dict[str, List[str]] = {t.lower(): [] for t in tl}
    for tid, c in db["column_names_original"]:
        if tid >= 0:
            out[tl[tid].lower()].append(c.lower())
    return out


def sql_to_ir(sql: str, dialect: str = "sqlite", schema=None,
              sqlite_dq: bool = True):
    """返回 (ir, raw_events)。解析失败抛异常。
    向后兼容 v1 的二元返回；需要 notes 时用 sql_to_ir_ex。"""
    ir, raw_events, _notes = sql_to_ir_ex(sql, dialect, schema, sqlite_dq)
    return ir, raw_events


def sql_to_ir_ex(sql: str, dialect: str = "sqlite", schema=None,
                 sqlite_dq: bool = True):
    """返回 (ir, raw_events, notes)。

    schema: {表名小写: [列名小写]}。传入后可把**无表限定**的列引用也解析到
    真实表名(实测占全部列引用的 15.9%)。不传则这些列保持无 table 字段,
    L4 语法约束在它们上失效。

    sqlite_dq: [FIX-17] 按 SQLite 双引号回退把字符串值转为字面量(需 schema)。
    False 复现 v4 行为(双引号取值保留为 quoted 列节点)。"""
    ctx = ConvertContext(schema=schema)
    tree = sqlglot.parse_one(sql, read=dialect)
    if sqlite_dq:
        ctx.dq_strings = sqlite_dq_string_names(sql, tree, schema, dialect)
    ir = conv_query(tree, ctx)
    return ir, ctx.raw_events, ctx.notes
