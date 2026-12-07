"""
JSON-IR → SQL 编译器  (v2)
============================

设计原则:
1. JSON-IR 是一棵与 SQL 语法树同构、但更规整的关系代数树。
2. 任何 SQL 结构(子查询/窗口/CTE/集合运算)都是树上的节点，支持无限嵌套。
3. 表达式(expr)、条件(cond)、数据源(source)三层保留 raw 逃生舱作为安全网，
   但可用 strict=True 关闭 —— 论文里宣称"零 raw"时必须用 strict 模式编译。
4. 编译过程是确定性的递归下降：只要 JSON 合法，SQL 一定语法合法。

方言: 以 SQLite / BIRD 为主，dialect 参数预留扩展点。

节点速查(每个 dict 用一个 tag 字段区分类型):
  表达式 expr:  column / star / literal / keyword / func / window / binop / neg /
                case / cast / subquery / cond / raw
  条件  cond:  compare / and / or / not / in / exists / between / is_null /
                truthy / raw
  数据源 source: table / subquery / join / raw
  查询  query: 顶层结构(见 compile_query)

v2 相对 v1 的变化:
  [FIX-5] window.frame 支持结构化 dict（v1 只接受 SQL 文本，那是隐藏 raw）；
          字符串形式仍然兼容，但会被 strict 模式拒绝。
  [FIX-2] order_by 的 nulls 字段在 v1 已支持，v2 保持并补上校验。
  [NEW]   strict 模式：遇到任何 raw 节点直接抛错，用于"零逃生舱"的形式化验证。
  [NEW]   raw 使用计数器 stats，编译后可查。

v3 相对 v2 的变化(只改非 SQLite 后端；20,655 条 gold IR 的 SQLite 输出逐字不变):
  与 sqlglot 转译逐构造对照(transpile_baseline.py)后修正的方言错误 ——
  STRFTIME 格式码按方言翻译(%M 在 MySQL 中是月份名)、'%J' 与 JULIANDAY 改用精确公式；
  SQL Server 的 OFFSET…FETCH 补 ORDER BY；MySQL 的 CAST 类型名、|| 拼接、IN 子查询带 LIMIT；
  REAL 改为各方言的双精度类型；PG/SQL Server 的除法用 NULLIF 保持除零得 NULL；
  PG 的 LIKE 改为 ILIKE；MySQL 的 LENGTH 改为 CHAR_LENGTH；SQL Server 的 STRING_AGG；
  DATE/DATETIME/TIME 的无参(当前 UTC 时间)与单参形式统一处理，带修饰符的一律拒绝；
  TOTAL 改为 COALESCE(SUM(x), 0)。

v4 相对 v3 的变化(标识符加引号规则，影响所有方言):
  [FIX-15] 保留字表原为手写，缺 TRANSACTION 等：BIRD train 的 `transaction` 表在
          FROM 中因 gold 带引号而保留了引号，但转换器补出的列限定符不带引号标记，
          输出 `transaction.TransactionID`，SQLite 预编译报语法错误(sqlglot 能解析，
          所以“语法回验”没有发现)。现按 SQLite 3.51 实测补齐：147 个关键字中在
          任一标识符位置不加引号即报错的 63 个全部并入 RESERVED。
  [FIX-16] 以数字开头的标识符(BIRD train `1st_quarter_payroll`、Spider
          `18_49_Rating_Share`)原先不加引号，SQLite 会把它切成数字 token。
"""
from typing import Any, Dict, List, Optional


class SQLCompileError(Exception):
    pass


class RawNotAllowed(SQLCompileError):
    """strict 模式下遇到 raw 节点。"""


# SQL 关键字常量: 语法上不是函数, 必须裸写不带括号
NILADIC = {"CURRENT_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME"}

# SQL 保留字: 作为标识符出现时必须加引号 (如 BIRD 的 `order` 表)
RESERVED = {
    "ORDER", "GROUP", "BY", "FROM", "WHERE", "SELECT", "JOIN", "LIMIT",
    "TO", "IS", "IN", "AND", "OR", "NOT", "CASE", "WHEN", "THEN", "END",
    "CAST", "DISTINCT", "UNION", "LEFT", "RIGHT", "INNER", "OUTER", "ON",
    "AS", "DESC", "ASC", "BETWEEN", "LIKE", "EXISTS", "HAVING", "SET",
    "TABLE", "INDEX", "KEY", "DEFAULT", "CHECK", "PRIMARY", "FOREIGN",
    "REFERENCES", "VALUES", "INSERT", "UPDATE", "DELETE", "CREATE",
    "DROP", "ALTER", "OFFSET", "OVER", "NULL", "ALL", "ANY", "SOME",
}
# [FIX-15] SQLite 3.51.1 实测：以下关键字在 FROM 表名、列限定符、列名、WHERE/ORDER BY/
# GROUP BY 中的列、表别名、列别名、函数参数这 10 个位置中至少一处不加引号即报错。
# 由 147 个官方关键字逐一探测得到(其余 84 个在全部位置都能按标识符回退)。
SQLITE_RESERVED = {
    "ADD", "ALL", "ALTER", "AND", "AS", "AUTOINCREMENT", "BETWEEN", "CASE",
    "CAST", "CHECK", "COLLATE", "COMMIT", "CONSTRAINT", "CREATE",
    "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "DEFAULT",
    "DEFERRABLE", "DELETE", "DISTINCT", "DROP", "ELSE", "ESCAPE", "EXCEPT",
    "EXISTS", "FOREIGN", "FROM", "GROUP", "HAVING", "IN", "INDEX", "INSERT",
    "INTERSECT", "INTO", "IS", "ISNULL", "JOIN", "LIMIT", "NOT", "NOTHING",
    "NOTNULL", "NULL", "ON", "OR", "ORDER", "PRIMARY", "RAISE", "REFERENCES",
    "RETURNING", "SELECT", "SET", "TABLE", "THEN", "TO", "TRANSACTION",
    "UNION", "UNIQUE", "UPDATE", "USING", "VALUES", "WHEN", "WHERE",
}
RESERVED = RESERVED | SQLITE_RESERVED

SET_OP_SQL = {"union": "UNION", "union_all": "UNION ALL",
              "intersect": "INTERSECT", "except": "EXCEPT"}

JOIN_SQL = {"inner": "INNER", "left": "LEFT", "right": "RIGHT",
            "full": "FULL OUTER", "cross": "CROSS"}


# ================================================================ 方言
#
# **为什么方言无关是这个方案的核心能力**
#
# 生成 SQL 的路线里，方言绑死在模型输出上:换 MySQL 就要换 prompt、
# 换 few-shot、甚至重新微调。做约束解码的话(如 PICARD)还要为每种方言
# 重写一套增量解析器。
#
# 本方案的 IR 不含任何方言信息 —— 同一份 IR 编译到不同后端即可。
# 一个模型、一份训练数据、一套语法，通吃 SQLite / MySQL / PostgreSQL /
# SQL Server。这对国内中小企业(达梦、人大金仓、MySQL 混用)是真实痛点。
#
# 方言差异集中在四类，全部收敛到 Dialect 的方法里:
#   ① 标识符引用符      `x` / "x" / [x]
#   ② 布尔语义          SQLite/MySQL 布尔可当数值用，PG/MSSQL 不行
#   ③ 函数名与签名      SUBSTR/SUBSTRING、INSTR/POSITION/CHARINDEX ...
#   ④ 分页语法          LIMIT/OFFSET  vs  OFFSET...FETCH


class Dialect:
    """方言基类，默认实现即 SQLite。换方言只需继承并覆盖差异项。"""

    name = "sqlite"
    quote_char = '"'          # 标识符引用符(成对)
    supports_bool_as_number = True   # `SUM(a=1)` 是否合法
    limit_style = "limit"     # limit | fetch
    # 函数名映射: IR 的规范名 → 本方言的名字。None 表示不支持，需降级
    func_map: Dict[str, Optional[str]] = {}

    def quote_ident(self, ident: str, force: bool = False) -> str:
        if ident == "*" or ident is None:
            return ident
        q = self.quote_char
        need = (force
                or ident.upper() in RESERVED
                or ident[:1].isdigit()                     # [FIX-16]
                or any(c in ident for c in ' -.()')
                or not ident.replace('_', '').isalnum())
        if not need:
            return ident
        if q == "[":                      # SQL Server 的 [x]
            return "[" + ident.replace("]", "]]") + "]"
        return q + ident.replace(q, q * 2) + q

    def quote_str(self, value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    def limit_clause(self, limit: Optional[int], offset: Optional[int]) -> str:
        if self.limit_style == "fetch":   # SQL Server / 标准 SQL
            parts = []
            if offset is not None or limit is not None:
                parts.append(f"OFFSET {int(offset or 0)} ROWS")
            if limit is not None:
                parts.append(f"FETCH NEXT {int(limit)} ROWS ONLY")
            return " ".join(parts)
        parts = []
        if limit is not None:
            parts.append(f"LIMIT {int(limit)}")
        if offset is not None:
            parts.append(f"OFFSET {int(offset)}")
        return " ".join(parts)

    def supports_nulls_modifier(self) -> bool:
        return True

    def map_func(self, name: str) -> Optional[str]:
        """None = 本方言无此函数，编译器会尝试降级或报错。"""
        return self.func_map.get(name, name)

    def compile_func(self, name: str, args: List[str],
                     distinct: str = "") -> Optional[str]:
        """给方言一个改写函数调用形态的机会(参数顺序/语法都可能不同)。
        返回 None 表示走默认的 NAME(args)。"""
        return None

    # ---- [v3] 以下钩子的默认实现即 SQLite 的输出，非 SQLite 方言按需覆盖 ----
    # 这些钩子来自与 sqlglot 转译的逐构造对照(transpile_baseline.py)：
    # 对照发现的方言错误在此集中修正，SQLite 输出逐字不变。
    def cast_type(self, t: str) -> str:
        """CAST 目标类型名。SQLite 的 REAL 是 8 字节双精度。"""
        return t

    def concat(self, left: str, right: str) -> str:
        """SQLite 的 || 拼接(任一侧为 NULL 结果为 NULL)。"""
        return f"({left} || {right})"

    def divide(self, left: str, right: str) -> str:
        """SQLite 除以 0 得 NULL；PG / SQL Server 会报错。"""
        return f"({left} / {right})"

    def compare_op(self, op: str) -> str:
        return op

    def paging_order(self, q: Dict[str, Any], is_set_op: bool) -> Optional[str]:
        """分页但没有 ORDER BY 时需要补的排序子句(SQL Server 的 OFFSET 必须有 ORDER BY)。"""
        return None

    def in_subquery(self, sub_sql: str, sub_q: Dict[str, Any]) -> str:
        """IN (子查询) 的子查询文本(MySQL 不支持 IN 子查询里直接带 LIMIT)。"""
        return sub_sql


# ---------------------------------------------------------------- [v3] 日期函数
# STRFTIME 的格式串在各方言里写法不同(SQLite 的 %M 是分钟，MySQL 的 %M 是月份名)。
# 只翻译语料中出现、且各方言有确定等价写法的格式码；其余格式码显式报错，
# 而不是输出语法合法、语义不同的 SQL。
_STRF_CODES = {
    #       MySQL   PG      SQL Server
    "Y": ("%Y", "YYYY", "yyyy"),
    "m": ("%m", "MM", "MM"),
    "d": ("%d", "DD", "dd"),
    "H": ("%H", "HH24", "HH"),
    "M": ("%i", "MI", "mm"),
    "S": ("%S", "SS", "ss"),
}
_STRF_COL = {"mysql": 0, "postgres": 1, "mssql": 2}


def _sql_string_value(arg_sql: str) -> Optional[str]:
    """若编译后的参数是单引号字符串字面量，返回其值，否则 None。"""
    if len(arg_sql) >= 2 and arg_sql[0] == "'" and arg_sql[-1] == "'":
        inner = arg_sql[1:-1]
        if "'" not in inner.replace("''", ""):
            return inner.replace("''", "'")
    return None


def _strftime_format(dialect_name: str, fmt: str) -> str:
    """把 SQLite 的 strftime 格式串翻译成目标方言的格式串。"""
    col = _STRF_COL[dialect_name]
    out, i = [], 0
    while i < len(fmt):
        ch = fmt[i]
        if ch == "%" and i + 1 < len(fmt):
            code = fmt[i + 1]
            i += 2
            if code == "%":
                lit = "%"
            elif code in _STRF_CODES:
                out.append(_STRF_CODES[code][col])
                continue
            else:
                raise SQLCompileError(
                    f"方言 {dialect_name} 无法表达 strftime 格式码 %{code}")
        else:
            lit = ch
            i += 1
        # 字面字符：各方言转义规则不同
        if dialect_name == "mysql":
            out.append("%%" if lit == "%" else lit)
        elif dialect_name == "postgres":
            out.append(f'"{lit}"' if lit.isalpha() else lit)
        else:  # SQL Server FORMAT(.NET 格式串)：字母与 : / % \ 需转义
            out.append("\\" + lit if (lit.isalpha() or lit in ":/%\\") else lit)
        if lit in "'\"":
            raise SQLCompileError(f"方言 {dialect_name} 的格式串不支持引号字符")
    return "".join(out)


def _strftime_or_fail(dialect, args: List[str]) -> str:
    """STRFTIME(fmt, timevalue)。fmt 必须是字符串字面量；'%J' 等价于 JULIANDAY。"""
    name = dialect.name
    if len(args) != 2:
        raise SQLCompileError(f"方言 {name} 无法表达带修饰符的 STRFTIME({', '.join(args)})")
    fmt = _sql_string_value(args[0])
    if fmt is None:
        raise SQLCompileError(f"方言 {name} 的 STRFTIME 格式串必须是字面量: {args[0]}")
    value = dialect.time_value(args[1])
    if fmt == "%J":
        return dialect.julianday(value)
    return dialect.format_time(value, _strftime_format(name, fmt))


def _date_func(dialect, name: str, args: List[str], native: Dict[str, bool]) -> str:
    """[v3] SQLite 的 DATE / DATETIME / TIME。

    无参数时取当前 UTC 日期/时间(SQLite 的 'now' 为 UTC)；单参数等价于类型转换；
    多参数带 SQLite 日期修饰符，没有跨方言等价语法，显式拒绝。
    native[name] 为 True 时单参数直接保留同名函数(如 MySQL 的 DATE(x))。
    """
    target = {"DATE": "DATE", "TIME": "TIME", "DATETIME": dialect.datetime_type}[name]
    if not args:
        now = dialect.now_utc
        return now if name == "DATETIME" else f"CAST({now} AS {target})"
    if len(args) == 1:
        return f"{name}({args[0]})" if native.get(name) else f"CAST({args[0]} AS {target})"
    raise SQLCompileError(
        f"方言 {dialect.name} 无法表达带修饰符的 {name}({', '.join(args)}) —— "
        f"SQLite 的日期修饰符无跨方言等价语法")


class SQLiteDialect(Dialect):
    name = "sqlite"


def _safe_divide(left: str, right: str) -> str:
    """除数为非零数值常量时无需保护，否则用 NULLIF 保持 SQLite 的除零得 NULL。"""
    try:
        if float(right) != 0:
            return f"({left} / {right})"
    except ValueError:
        pass
    return f"({left} / NULLIF({right}, 0))"


def _has_paging(q: Dict[str, Any]) -> bool:
    return isinstance(q, dict) and (q.get("limit") is not None
                                    or q.get("offset") is not None)


def _total(args: List[str], distinct: str) -> str:
    """SQLite 的 TOTAL(x) 对空集返回 0.0，SUM 返回 NULL。"""
    return f"COALESCE(SUM({distinct}{', '.join(args)}), 0)"


class MySQLDialect(Dialect):
    name = "mysql"
    quote_char = "`"
    supports_bool_as_number = True
    # LENGTH 在 MySQL 中按字节计数，SQLite 按字符计数 → CHAR_LENGTH
    func_map = {"INSTR": "INSTR", "SUBSTR": "SUBSTRING", "LENGTH": "CHAR_LENGTH",
                "GROUP_CONCAT": "GROUP_CONCAT", "TOTAL": "SUM",
                "STRFTIME": None, "JULIANDAY": None,
                "DATETIME": None, "IIF": "IF"}
    # 注:DATETIME 在下面的 compile_func 里改写，map 里的 None 不会生效
    # MySQL 的 CAST 不接受 INTEGER / TEXT；REAL 显式写成 DOUBLE(需 MySQL 8.0.17+)
    _cast = {"INTEGER": "SIGNED", "INT": "SIGNED", "TEXT": "CHAR", "REAL": "DOUBLE"}
    now_utc = "UTC_TIMESTAMP()"
    datetime_type = "DATETIME"

    def cast_type(self, t):
        return self._cast.get(str(t).upper(), t)

    def concat(self, left, right):
        return f"CONCAT({left}, {right})"     # 默认模式下 || 是逻辑或

    def in_subquery(self, sub_sql, sub_q):
        # MySQL 不支持 IN (SELECT ... LIMIT n)，套一层派生表即可
        if _has_paging(sub_q):
            return f"SELECT * FROM (\n{sub_sql}\n) AS in_sub"
        return sub_sql

    def time_value(self, v):
        return "UTC_TIMESTAMP()" if (_sql_string_value(v) or "").lower() == "now" else v

    def julianday(self, v):
        # 只保留整数日(足以表达日期差)，丢失一天之内的小数部分
        return f"TO_DAYS({v})"

    def format_time(self, v, fmt):
        return f"DATE_FORMAT({v}, '{fmt}')"

    def compile_func(self, name, args, distinct=""):
        # STRFTIME('%Y', col) → DATE_FORMAT(col, '%Y')  —— 参数顺序相反，格式码需翻译
        if name == "STRFTIME":
            return _strftime_or_fail(self, args)
        # JULIANDAY(x) 用于日期差 → TO_DAYS(x)
        if name == "JULIANDAY" and len(args) == 1:
            return self.julianday(self.time_value(args[0]))
        if name in ("DATE", "DATETIME", "TIME"):
            return _date_func(self, name, args, {"DATE": True, "TIME": True})
        if name == "TOTAL":
            return _total(args, distinct)
        return None

    def supports_nulls_modifier(self) -> bool:
        return False          # MySQL 8 之前不支持 NULLS FIRST/LAST


class PostgresDialect(Dialect):
    name = "postgres"
    quote_char = '"'
    supports_bool_as_number = False      # 关键差异:布尔不能当数值
    func_map = {"SUBSTR": "SUBSTRING", "INSTR": "POSITION",
                "GROUP_CONCAT": "STRING_AGG", "TOTAL": "SUM",
                "STRFTIME": None, "JULIANDAY": None, "IIF": None,
                "DATETIME": None}
    # PG 的 REAL 是 4 字节单精度，SQLite 的 REAL 是 8 字节双精度
    _cast = {"REAL": "DOUBLE PRECISION"}
    now_utc = "(CURRENT_TIMESTAMP AT TIME ZONE 'UTC')"
    datetime_type = "TIMESTAMP"

    def cast_type(self, t):
        return self._cast.get(str(t).upper(), t)

    def divide(self, left, right):
        return _safe_divide(left, right)

    def compare_op(self, op):
        # SQLite 的 LIKE 对 ASCII 不区分大小写，PG 的 LIKE 区分
        return "ILIKE" if str(op).upper() == "LIKE" else op

    def time_value(self, v):
        if (_sql_string_value(v) or "").lower() == "now":
            return "(CURRENT_TIMESTAMP AT TIME ZONE 'UTC')"
        return f"CAST({v} AS TIMESTAMP)"

    def julianday(self, v):
        return f"(EXTRACT(EPOCH FROM {v}) / 86400 + 2440587.5)"

    def format_time(self, v, fmt):
        return f"TO_CHAR({v}, '{fmt}')"

    def compile_func(self, name, args, distinct=""):
        if name == "INSTR" and len(args) == 2:
            return f"POSITION({args[1]} IN {args[0]})"     # 参数顺序相反
        if name == "STRFTIME":
            return _strftime_or_fail(self, args)
        if name == "GROUP_CONCAT":
            inner = ", ".join(args) if len(args) > 1 else f"{args[0]}, ','"
            return f"STRING_AGG({distinct}{inner})"
        if name == "JULIANDAY" and len(args) == 1:
            return self.julianday(self.time_value(args[0]))
        if name in ("DATE", "DATETIME", "TIME"):
            return _date_func(self, name, args, {})
        if name == "TOTAL":
            return _total(args, distinct)
        return None


class MSSQLDialect(Dialect):
    name = "mssql"
    quote_char = "["
    supports_bool_as_number = False
    limit_style = "fetch"                # OFFSET ... FETCH NEXT
    func_map = {"SUBSTR": "SUBSTRING", "INSTR": "CHARINDEX",
                "GROUP_CONCAT": "STRING_AGG", "TOTAL": "SUM",
                "LENGTH": "LEN", "STRFTIME": None, "JULIANDAY": None,
                "IIF": "IIF", "DATETIME": None}
    # REAL 是 float(24) 单精度；TEXT 是废弃类型，不能参与 = 比较
    _cast = {"REAL": "FLOAT", "TEXT": "NVARCHAR(MAX)"}
    now_utc = "SYSUTCDATETIME()"
    datetime_type = "DATETIME2"

    def cast_type(self, t):
        return self._cast.get(str(t).upper(), t)

    def concat(self, left, right):
        # + 只对字符串做拼接；先转成字符串，NULL 仍传播(与 SQLite 的 || 一致)
        return f"(CAST({left} AS NVARCHAR(MAX)) + CAST({right} AS NVARCHAR(MAX)))"

    def divide(self, left, right):
        return _safe_divide(left, right)

    def paging_order(self, q, is_set_op):
        # OFFSET…FETCH 必须跟在 ORDER BY 之后；SQLite 无序 LIMIT 返回的行本就不确定。
        # 集合运算与 DISTINCT 的 ORDER BY 项必须出现在投影里，因此用序号 1。
        if is_set_op or q.get("distinct"):
            return "ORDER BY 1"
        return "ORDER BY (SELECT NULL)"

    def time_value(self, v):
        if (_sql_string_value(v) or "").lower() == "now":
            return "SYSUTCDATETIME()"
        return f"CAST({v} AS DATETIME2)"

    def julianday(self, v):
        return (f"(CAST(DATEDIFF_BIG(SECOND, '1970-01-01', {v}) AS FLOAT) / 86400"
                f" + 2440587.5)")

    def format_time(self, v, fmt):
        return f"FORMAT({v}, '{fmt}', 'en-US')"

    def compile_func(self, name, args, distinct=""):
        if name == "INSTR" and len(args) == 2:
            return f"CHARINDEX({args[1]}, {args[0]})"      # 参数顺序相反
        if name == "STRFTIME":
            return _strftime_or_fail(self, args)
        if name == "JULIANDAY" and len(args) == 1:
            return self.julianday(self.time_value(args[0]))
        if name in ("DATE", "DATETIME", "TIME"):
            return _date_func(self, name, args, {})         # T-SQL 没有 DATE()/TIME() 函数
        if name == "GROUP_CONCAT":
            if distinct:
                raise SQLCompileError("方言 mssql 的 STRING_AGG 不支持 DISTINCT")
            sep = args[1] if len(args) > 1 else "','"
            return f"STRING_AGG({args[0]}, {sep})"         # 分隔符参数必填
        if name == "TOTAL":
            return _total(args, distinct)
        return None

    def supports_nulls_modifier(self) -> bool:
        return False

    def quote_str(self, value: str) -> str:
        return "N'" + value.replace("'", "''") + "'"       # Unicode 字面量


DIALECTS = {
    "sqlite": SQLiteDialect,
    "mysql": MySQLDialect,
    "postgres": PostgresDialect,
    "postgresql": PostgresDialect,
    "mssql": MSSQLDialect,
    "sqlserver": MSSQLDialect,
}


def get_dialect(name) -> Dialect:
    if isinstance(name, Dialect):
        return name
    cls = DIALECTS.get(str(name).lower())
    if cls is None:
        raise SQLCompileError(
            f"未知方言 {name}，可选: {sorted(set(DIALECTS))}")
    return cls()


class Compiler:
    def __init__(self, dialect=None, strict: bool = False):
        self.d = get_dialect(dialect) if dialect is not None else SQLiteDialect()
        self.strict = strict
        self.stats: Dict[str, int] = {"raw_expr": 0, "raw_cond": 0,
                                      "raw_source": 0, "raw_frame": 0}
        # [L4] IR 里 column.table 存的是**真实表名**(+ 自连接时的 occ)。
        # 编译时要换回 FROM 中声明的别名 —— 这个栈按查询作用域维护
        # {(表名小写, occ): 别名}。
        self.alias_stack: List[Dict[tuple, str]] = []

    def _lookup_alias(self, table: str, occ: int = 0) -> str:
        for sc in reversed(self.alias_stack):
            hit = sc.get((table.lower(), occ))
            if hit:
                return hit
        return table

    def _scan_aliases(self, src: Dict[str, Any], out: Dict[tuple, str]) -> None:
        """扫描 FROM 树,建立 (表名, occ) → 别名 的映射。子查询不下钻。"""
        if not isinstance(src, dict):
            return
        kind = src.get("source")
        if kind == "table":
            name = src["name"]
            occ = sum(1 for (t, _), _ in out.items() if t == name.lower())
            out[(name.lower(), occ)] = src.get("alias") or name
        elif kind == "subquery":
            if src.get("alias"):
                out[(src["alias"].lower(), 0)] = src["alias"]
        elif kind == "join":
            self._scan_aliases(src.get("left"), out)
            self._scan_aliases(src.get("right"), out)

    # ---------- raw 统一入口 ----------
    def _raw(self, kind: str, sql_text: str) -> str:
        if self.strict:
            raise RawNotAllowed(f"strict 模式禁止 raw 节点: [{kind}] {sql_text[:80]}")
        self.stats[kind] = self.stats.get(kind, 0) + 1
        return sql_text

    # ---------- 顶层查询 ----------
    def compile_query(self, q: Dict[str, Any]) -> str:
        if not isinstance(q, dict):
            raise SQLCompileError(f"query 必须是 dict, 得到 {type(q).__name__}")

        # 集合运算优先(UNION/INTERSECT/EXCEPT)
        if q.get("set_op"):
            so = q["set_op"]
            if so.get("op") not in SET_OP_SQL:
                raise SQLCompileError(f"未知集合运算: {so.get('op')}")
            op = SET_OP_SQL[so["op"]]
            operands = so.get("operands") or []
            if len(operands) < 2:
                raise SQLCompileError("set_op 至少需要 2 个 operand")
            body = f" {op} ".join(self.compile_query(sub) for sub in operands)
            tail = self._order_limit(q, is_set_op=True)
            return (body + (" " + tail if tail else "")).strip()

        # [L4] 进入新作用域:先扫 FROM 建立 (真实表名, occ) → 别名 映射，
        # 因为 SELECT/WHERE 里的列引用要用它换回别名
        scope: Dict[tuple, str] = {}
        if q.get("from"):
            self._scan_aliases(q["from"], scope)
        self.alias_stack.append(scope)
        try:
            return self._compile_select_body(q)
        finally:
            self.alias_stack.pop()

    def _compile_select_body(self, q: Dict[str, Any]) -> str:
        parts: List[str] = []

        # WITH (CTE)
        if q.get("with"):
            ctes = []
            for cte in q["with"]:
                name = self.d.quote_ident(cte["name"])
                sub = self.compile_query(cte["query"])
                ctes.append(f"{name} AS (\n{self._indent(sub)}\n)")
            recursive = any(c.get("recursive") for c in q["with"])
            parts.append(("WITH RECURSIVE " if recursive else "WITH ")
                         + ",\n".join(ctes))

        # SELECT
        distinct = "DISTINCT " if q.get("distinct") else ""
        if not q.get("select"):
            raise SQLCompileError("query 缺少 select")
        select_items = [self._compile_select_item(it) for it in q["select"]]
        parts.append(f"SELECT {distinct}" + ", ".join(select_items))

        # FROM
        if q.get("from"):
            parts.append("FROM " + self._compile_source(q["from"]))

        # WHERE
        if q.get("where"):
            parts.append("WHERE " + self._compile_cond(q["where"]))

        # GROUP BY
        if q.get("group_by"):
            gb = ", ".join(self._compile_expr(e) for e in q["group_by"])
            parts.append("GROUP BY " + gb)

        # HAVING
        if q.get("having"):
            parts.append("HAVING " + self._compile_cond(q["having"]))

        # ORDER BY / LIMIT / OFFSET
        tail = self._order_limit(q)
        if tail:
            parts.append(tail)

        return "\n".join(parts)

    def _order_limit(self, q: Dict[str, Any], is_set_op: bool = False) -> str:
        segs = []
        if q.get("order_by"):
            segs.append("ORDER BY " + ", ".join(
                self._compile_ordered(o) for o in q["order_by"]))
        elif _has_paging(q):
            extra = self.d.paging_order(q, is_set_op)
            if extra:
                segs.append(extra)
        lc = self.d.limit_clause(q.get("limit"), q.get("offset"))
        if lc:
            segs.append(lc)
        return "\n".join(segs)

    def _compile_ordered(self, o: Dict[str, Any]) -> str:
        e = self._compile_expr(o["expr"])
        direction = str(o.get("dir", "asc")).upper()
        if direction not in ("ASC", "DESC"):
            raise SQLCompileError(f"未知排序方向: {o.get('dir')}")
        nulls = ""
        if o.get("nulls") and self.d.supports_nulls_modifier():
            nv = str(o["nulls"]).upper()
            if nv not in ("FIRST", "LAST"):
                raise SQLCompileError(f"未知 nulls 取值: {o['nulls']}")
            nulls = f" NULLS {nv}"
        return f"{e} {direction}{nulls}"

    # ---------- SELECT 项 ----------
    def _compile_select_item(self, item: Dict[str, Any]) -> str:
        # 允许 item 直接就是一个 expr 节点，或 {expr:..., as:...}
        inner = item["expr"] if ("expr" in item and isinstance(item["expr"], dict)) \
            else item
        e = self._compile_expr(inner)
        alias = item.get("as")
        if alias:
            return f"{e} AS {self.d.quote_ident(alias)}"
        return e

    # ---------- 数据源 FROM ----------
    def _compile_source(self, s: Dict[str, Any]) -> str:
        kind = s.get("source")
        if kind == "table":
            name = self.d.quote_ident(s["name"], force=s.get("quoted", False))
            alias = s.get("alias")
            return f"{name} AS {self.d.quote_ident(alias)}" if alias else name
        if kind == "subquery":
            sub = self.compile_query(s["query"])
            alias = s.get("alias")
            head = f"(\n{self._indent(sub)}\n)"
            return f"{head} AS {self.d.quote_ident(alias)}" if alias else head
        if kind == "join":
            jt = str(s.get("join_type", "inner")).lower()
            if jt not in JOIN_SQL:
                raise SQLCompileError(f"未知 join_type: {jt}")
            left = self._compile_source(s["left"])
            right = self._compile_source(s["right"])
            if jt == "cross":
                return f"{left} CROSS JOIN {right}"
            # [FIX-11] USING (col, ...) 是 ON 之外的第二种连接谓词写法
            if s.get("using"):
                cols = ", ".join(self.d.quote_ident(c) for c in s["using"])
                return f"{left} {JOIN_SQL[jt]} JOIN {right} USING ({cols})"
            if not s.get("on"):
                raise SQLCompileError(f"{jt} join 缺少 on 或 using")
            return f"{left} {JOIN_SQL[jt]} JOIN {right} ON {self._compile_cond(s['on'])}"
        if kind == "raw":
            return self._raw("raw_source", s["sql"])
        raise SQLCompileError(f"未知 source 类型: {kind}")

    # ---------- 表达式 ----------
    def _compile_expr(self, e: Any) -> str:
        if not isinstance(e, dict):
            # 允许裸标量(数字/字符串)作为字面量的简写
            return self._literal_scalar(e)
        tag = e.get("expr")
        if tag == "column":
            tbl = e.get("table")
            col = e["name"]
            col_q = "*" if col == "*" else self.d.quote_ident(
                col, force=e.get("quoted", False))
            if tbl:
                # [L4] IR 存真实表名，输出时换回 FROM 里声明的别名
                ref = self._lookup_alias(tbl, e.get("occ", 0))
                tbl_q = self.d.quote_ident(ref, force=e.get("table_quoted", False))
                return f"{tbl_q}.{col_q}"
            return col_q
        if tag == "star":
            tbl = e.get("table")
            return f"{self.d.quote_ident(tbl)}.*" if tbl else "*"
        if tag == "literal":
            return self._literal_scalar(e["value"], e.get("dtype"))
        if tag == "func":
            name = str(e["name"]).upper()
            args = e.get("args", [])
            if name in NILADIC and not args:
                return name  # CURRENT_TIMESTAMP 等关键字常量, 不带括号
            distinct = "DISTINCT " if e.get("distinct") else ""
            if len(args) == 1 and isinstance(args[0], dict) \
                    and args[0].get("expr") == "star":
                arg_list = ["*"]
            else:
                arg_list = [self._compile_expr(a) for a in args]

            # 方言可以整体改写调用形态(参数顺序常不同):
            #   INSTR(s, sub) → POSITION(sub IN s) / CHARINDEX(sub, s)
            #   STRFTIME(fmt, d) → DATE_FORMAT(d, fmt) / TO_CHAR(d, fmt)
            rewritten = self.d.compile_func(name, arg_list, distinct)
            if rewritten is not None:
                return rewritten

            mapped = self.d.map_func(name)
            if mapped is None:
                raise SQLCompileError(
                    f"方言 {self.d.name} 不支持函数 {name}(且无改写规则)")
            return f"{mapped}({distinct}{', '.join(arg_list)})"
        if tag == "window":
            return self._compile_window(e)
        if tag == "binop":
            left = self._compile_expr(e["left"])
            right = self._compile_expr(e["right"])
            if e["op"] == "||":
                return self.d.concat(left, right)
            if e["op"] == "/":
                return self.d.divide(left, right)
            return f"({left} {e['op']} {right})"
        if tag == "neg":
            return f"-{self._compile_expr(e['operand'])}"
        if tag == "keyword":
            # 关键字型参数(TIMESTAMPDIFF 的 YEAR 等)，裸写不加引号、不改大小写
            return str(e["name"])
        if tag == "case":
            segs = ["CASE"]
            for c in e["cases"]:
                segs.append(f"WHEN {self._compile_cond(c['when'])} "
                            f"THEN {self._compile_expr(c['then'])}")
            if e.get("else") is not None:
                segs.append(f"ELSE {self._compile_expr(e['else'])}")
            segs.append("END")
            return " ".join(segs)
        if tag == "cast":
            return f"CAST({self._compile_expr(e['operand'])} AS {self.d.cast_type(e['to'])})"
        if tag == "subquery":
            return f"({self.compile_query(e['query'])})"
        if tag == "cond":
            # 布尔条件作表达式。SQLite/MySQL 里 `SUM(status='A')` 合法(真=1)，
            # 但 PostgreSQL / SQL Server 会报类型错误，必须降级成 CASE WHEN。
            # 这是 IR 方言无关性最实际的一个体现:同一份 IR，编译器按后端
            # 自动选择合法形态，模型无需知道目标是哪种数据库。
            inner = self._compile_cond(e["cond"])
            if self.d.supports_bool_as_number:
                return f"({inner})"
            return f"(CASE WHEN {inner} THEN 1 ELSE 0 END)"
        if tag == "raw":
            return self._raw("raw_expr", e["sql"])
        raise SQLCompileError(f"未知 expr 类型: {tag} (节点={e})")

    def _compile_window(self, e: Dict[str, Any]) -> str:
        inner = self._compile_expr(e["func"])
        segs = []
        if e.get("partition_by"):
            segs.append("PARTITION BY " + ", ".join(
                self._compile_expr(x) for x in e["partition_by"]))
        if e.get("order_by"):
            segs.append("ORDER BY " + ", ".join(
                self._compile_ordered(o) for o in e["order_by"]))
        frame = e.get("frame")
        if frame is not None:
            segs.append(self._compile_frame(frame))
        return f"{inner} OVER ({' '.join(segs)})"

    def _compile_frame(self, frame: Any) -> str:
        """[FIX-5] 结构化 frame。字符串形式向后兼容，但计为 raw。"""
        if isinstance(frame, str):
            return self._raw("raw_frame", frame)
        kind = str(frame.get("kind", "ROWS")).upper()
        if kind not in ("ROWS", "RANGE", "GROUPS"):
            raise SQLCompileError(f"未知 frame kind: {kind}")
        start = frame.get("start")
        start_side = frame.get("start_side")
        end = frame.get("end")
        end_side = frame.get("end_side")

        def bound(val, side):
            if val is None:
                return None
            v = str(val).upper()
            if v in ("CURRENT ROW", "UNBOUNDED"):
                return "CURRENT ROW" if v == "CURRENT ROW" else \
                    f"UNBOUNDED {str(side).upper()}" if side else "UNBOUNDED"
            return f"{v} {str(side).upper()}" if side else v

        b0, b1 = bound(start, start_side), bound(end, end_side)
        if b1:
            return f"{kind} BETWEEN {b0} AND {b1}"
        return f"{kind} {b0}" if b0 else kind

    @staticmethod
    def _literal_scalar(value: Any, dtype: Optional[str] = None) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, (int, float)):
            return str(value)
        return "'" + str(value).replace("'", "''") + "'"

    # ---------- 条件 ----------
    def _compile_cond(self, c: Dict[str, Any]) -> str:
        if not isinstance(c, dict):
            raise SQLCompileError(f"cond 必须是 dict, 得到 {type(c).__name__}")
        tag = c.get("cond")
        if tag == "compare":
            return (f"{self._compile_expr(c['left'])} {self.d.compare_op(c['op'])} "
                    f"{self._compile_expr(c['right'])}")
        if tag == "and":
            return "(" + " AND ".join(self._compile_cond(x)
                                      for x in c["operands"]) + ")"
        if tag == "or":
            return "(" + " OR ".join(self._compile_cond(x)
                                     for x in c["operands"]) + ")"
        if tag == "not":
            return f"NOT ({self._compile_cond(c['operand'])})"
        if tag == "in":
            left = self._compile_expr(c["expr"])
            neg = "NOT " if c.get("negated") else ""
            if "subquery" in c:
                sub = self.d.in_subquery(self.compile_query(c["subquery"]), c["subquery"])
                return f"{left} {neg}IN ({sub})"
            vals = ", ".join(self._compile_expr(v) for v in c["values"])
            return f"{left} {neg}IN ({vals})"
        if tag == "exists":
            neg = "NOT " if c.get("negated") else ""
            return f"{neg}EXISTS ({self.compile_query(c['subquery'])})"
        if tag == "between":
            return (f"{self._compile_expr(c['expr'])} BETWEEN "
                    f"{self._compile_expr(c['low'])} AND "
                    f"{self._compile_expr(c['high'])}")
        if tag == "is_null":
            neg = "NOT " if c.get("negated") else ""
            return f"{self._compile_expr(c['expr'])} IS {neg}NULL"
        if tag == "truthy":
            # 表达式直接作条件(WHERE 1 / WHERE flag)。
            # PG/MSSQL 要求条件位必须是布尔类型，数值表达式要显式比较。
            sql = self._compile_expr(c["expr"])
            if self.d.supports_bool_as_number:
                return sql
            return f"({sql}) <> 0"
        if tag == "raw":
            return self._raw("raw_cond", c["sql"])
        raise SQLCompileError(f"未知 cond 类型: {tag}")

    @staticmethod
    def _indent(sql: str, n: int = 2) -> str:
        pad = " " * n
        return "\n".join(pad + line for line in sql.split("\n"))


def compile_json(ir: Dict[str, Any], dialect="sqlite",
                 strict: bool = False) -> str:
    """IR → SQL。

    dialect: sqlite(默认) / mysql / postgres / mssql，或 Dialect 实例。
             **同一份 IR 可编译到任意后端** —— 这是本方案相对
             "直接生成 SQL"和"为每种方言自研增量解析器"的核心差异。
    strict:  True 时任何 raw 节点都会抛 RawNotAllowed。
    """
    return Compiler(dialect, strict=strict).compile_query(ir)


def compile_json_ex(ir: Dict[str, Any], dialect="sqlite",
                    strict: bool = False):
    """返回 (sql, stats)，stats 记录各类 raw 的使用次数。"""
    c = Compiler(dialect, strict=strict)
    return c.compile_query(ir), c.stats


def compile_all_dialects(ir: Dict[str, Any], strict: bool = False):
    """同一份 IR 编译到全部方言。返回 {方言名: sql 或 错误信息}。"""
    out = {}
    for name in ("sqlite", "mysql", "postgres", "mssql"):
        try:
            out[name] = compile_json(ir, name, strict=strict)
        except Exception as e:
            out[name] = f"<{type(e).__name__}: {e}>"
    return out
