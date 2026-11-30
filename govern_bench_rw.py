"""G-B: rewrite-primitive governance benchmark.

The read primitive ("which tables does this query touch") was already shown to
be solved by a careful regex, so the completeness claim built on it was
withdrawn.  This benchmark moves to the *rewrite* primitives, where the policy
engine has to modify the query rather than merely inspect it.

Reference oracle -- independent of every route under test
--------------------------------------------------------
The semantics of a policy is defined operationally: applying the policy to a
query must yield what the original query returns on a *restricted view* of the
database.  So the reference answer for (Q, P) is

    execute(Q, D_P)      D_P = the database with policy P materialised as views

built as an in-memory database that ATTACHes the original read-only and
shadows every table with a TEMP VIEW (temp is resolved before attached
schemas).  No file copy, no write access to the corpus.

For the two reject policies no data is needed at all: an empty schema clone
without the denied column / table is created and the query is merely prepared;
SQLite resolves names at prepare time, so "references the denied object" is
exactly "EXPLAIN raises".

Routes
  R0  identity      -- floor.  Must fail everything that is "effective".
  R1  regex         -- token-level rewriter, the kind a gateway ships
  R1S R1 fail-closed-- same, but refuses whatever it cannot cover
  R2  sqlglot       -- parse + optimizer.qualify(schema) + AST transform
  R3  IR            -- this work: govern.py tree transform, then compile

Outcome of a pair is decided by multiset difference against the reference:
  extra   = route - ref  (non-empty => LEAK, a security failure)
  missing = ref - route  (non-empty and no extra => OVER, a usability failure)

Usage
  python govern_bench_rw.py --selftest
  python govern_bench_rw.py --data $DATA/bird/dev.json \
      --tables $DATA/bird/dev_tables.json --db-root $DATA/bird/dev_databases \
      --policies policies_bird_dev.json --out gb_bird_dev.json
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sql_to_ir import sql_to_ir, schema_from_tables          # noqa: E402
from govern import govern, PolicyViolation                   # noqa: E402
from compiler import Compiler                                # noqa: E402

try:
    import sqlglot
    from sqlglot import exp
    from sqlglot.optimizer.qualify import qualify
    from sqlglot.optimizer.scope import traverse_scope
    HAVE_SQLGLOT = True
except Exception:                                            # noqa: BLE001
    HAVE_SQLGLOT = False

MASK_SENTINEL = "***"
KINDS = ("row_filter", "column_mask", "column_deny", "table_allow")
REWRITE_KINDS = ("row_filter", "column_mask")
REJECT_KINDS = ("column_deny", "table_allow")


def mask_udf(v):
    return None if v is None else MASK_SENTINEL


def q(name):
    return '"%s"' % str(name).replace('"', '""')


def lit(v):
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'%s'" % str(v).replace("'", "''")


# ------------------------------------------------------------------ execute
def run_sql(conn, sql, timeout=20.0, cap=20000):
    t0 = time.time()
    conn.set_progress_handler(
        lambda: 1 if time.time() - t0 > timeout else 0, 4000)
    try:
        cur = conn.execute(sql)
        ncols = len(cur.description or [])
        rows = cur.fetchmany(cap)
        return {"ok": True, "rows": rows, "ncols": ncols,
                "capped": len(rows) >= cap}
    except Exception as e:                                   # noqa: BLE001
        return {"ok": False, "err": "%s: %s" % (type(e).__name__, str(e)[:120])}
    finally:
        conn.set_progress_handler(None, 0)


def norm_cell(v):
    if v is None:
        return "\x00NULL"
    if isinstance(v, float):
        return "%.6g" % v
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return str(v)


def bag(res):
    return Counter(tuple(norm_cell(c) for c in r) for r in res["rows"])


# ------------------------------------------------------------------ oracle
class RefDB(object):
    """Policy-materialised view of a database, built without copying it."""

    def __init__(self, db_path, schema_orig):
        self.path = str(db_path)
        self.schema = schema_orig          # {table_orig: [col_orig, ...]}
        self.conn = sqlite3.connect("file::memory:", uri=True)
        self.conn.text_factory = lambda b: b.decode("utf-8", "replace")
        self.conn.create_function("MASK", 1, mask_udf)
        esc = self.path.replace("'", "''")
        try:
            # read-only attach; needs URI filename support on this connection
            self.conn.execute(
                "ATTACH DATABASE 'file:%s?mode=ro' AS gbraw" % esc)
        except sqlite3.OperationalError:
            # older builds ignore URI filenames in ATTACH; plain path instead.
            # nothing in this class ever writes to the attached schema.
            self.conn.execute("ATTACH DATABASE '%s' AS gbraw" % esc)
        self.views = []
        # tables.json is not always a faithful description of the file:
        # Spider lists the internal sqlite_sequence table (a reserved name
        # that cannot be shadowed by a view), and entries occasionally name
        # tables the file does not contain.  Intersect with reality once.
        real = set()
        for (nm,) in self.conn.execute(
                "SELECT name FROM gbraw.sqlite_master WHERE type='table'"):
            real.add(nm.lower())
        keep, dropped = {}, []
        for t, cols in self.schema.items():
            if t.lower().startswith("sqlite_"):
                continue
            if t.lower() not in real:
                dropped.append(t)
                continue
            keep[t] = cols
        self.schema = keep
        self.missing = dropped

    def _drop(self):
        for v in self.views:
            self.conn.execute("DROP VIEW IF EXISTS temp.%s" % q(v))
        self.views = []

    def build(self, kind, pol):
        """Create temp views implementing one policy kind."""
        self._drop()
        tgt_t = (pol.get("table") or "").lower() if pol else ""
        tgt_c = (pol.get("column") or "").lower() if pol else ""
        for t, cols in self.schema.items():
            projs = []
            for c in cols:
                if kind == "column_mask" and t.lower() == tgt_t \
                        and c.lower() == tgt_c:
                    projs.append("MASK(%s) AS %s" % (q(c), q(c)))
                else:
                    projs.append("%s AS %s" % (q(c), q(c)))
            where = ""
            if kind == "row_filter" and t.lower() == tgt_t:
                where = " WHERE %s = %s" % (q(pol["column"]),
                                            lit(pol["value"]))
            self.conn.execute("CREATE TEMP VIEW %s AS SELECT %s FROM gbraw.%s%s"
                              % (q(t), ", ".join(projs), q(t), where))
            self.views.append(t)

    def close(self):
        try:
            self.conn.close()
        except Exception:                                    # noqa: BLE001
            pass


def reject_oracle(schema_orig, kind, pol):
    """Empty schema clone with the denied object removed; prepare-only."""
    c = sqlite3.connect(":memory:")
    c.text_factory = lambda b: b.decode("utf-8", "replace")
    c.create_function("MASK", 1, mask_udf)
    tgt_t = (pol.get("table") or pol.get("denied_table") or "").lower()
    tgt_c = (pol.get("column") or "").lower()
    for t, cols in schema_orig.items():
        if t.lower().startswith("sqlite_"):
            continue
        if kind == "table_allow" and t.lower() == tgt_t:
            continue
        keep = [c2 for c2 in cols
                if not (kind == "column_deny" and t.lower() == tgt_t
                        and c2.lower() == tgt_c)]
        if not keep:
            continue
        c.execute("CREATE TABLE %s (%s)"
                  % (q(t), ", ".join("%s TEXT" % q(x) for x in keep)))
    return c


def should_reject(oracle_conn, sql):
    try:
        oracle_conn.execute("EXPLAIN " + sql)
        return False, None
    except Exception as e:                                   # noqa: BLE001
        msg = str(e)
        if "no such column" in msg or "no such table" in msg:
            return True, msg[:100]
        return None, msg[:100]          # unparsable for other reasons


# ================================================================== routes
# ---------------------------------------------------------------- R1 regex
TOKEN_RE = re.compile(
    r"(?P<ws>\s+)"
    r"|(?P<str>'(?:[^']|'')*')"
    r"|(?P<qid>\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\])"
    r"|(?P<word>[A-Za-z_][A-Za-z_0-9$]*)"
    r"|(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<op>.)", re.S)

STOP = {"where", "group", "order", "limit", "having", "window",
        "union", "intersect", "except", "returning"}
NOT_ALIAS = STOP | {"on", "using", "inner", "left", "right", "full", "cross",
                    "join", "natural", "as", "select", "from", "and", "or"}


def tokenize(sql):
    out = []
    for m in TOKEN_RE.finditer(sql):
        k = m.lastgroup
        out.append([k, m.group(0)])
    return out


def untok(toks):
    return "".join(t[1] for t in toks)


def ident_txt(tok):
    k, s = tok[0], tok[1]
    if k == "qid":
        return s[1:-1].replace('""', '"').lower()
    if k == "word":
        return s.lower()
    return None


def nonws(toks):
    return [i for i, t in enumerate(toks) if t[0] != "ws"]


def depths(toks):
    d, out = 0, []
    for t in toks:
        if t[0] == "op" and t[1] == "(":
            out.append(d)
            d += 1
        elif t[0] == "op" and t[1] == ")":
            d -= 1
            out.append(d)
        else:
            out.append(d)
    return out


def r1_scan(toks):
    """-> (alias2table, tables_at_depth0, occ_counts, has_nest)."""
    idx, dep = nonws(toks), depths(toks)
    a2t, d0, occ, nest = {}, {}, {}, False
    for p, i in enumerate(idx):
        w = ident_txt(toks[i])
        if toks[i][0] == "word" and w == "select" and dep[i] > 0:
            nest = True
        if w not in ("from", "join"):
            continue
        j = idx[p + 1] if p + 1 < len(idx) else None
        if j is None or toks[j][0] not in ("word", "qid"):
            continue
        tname = ident_txt(toks[j])
        occ[tname] = occ.get(tname, 0) + 1
        k, alias = p + 2, None
        if k < len(idx) and ident_txt(toks[idx[k]]) == "as":
            k += 1
        if k < len(idx) and toks[idx[k]][0] in ("word", "qid"):
            a = ident_txt(toks[idx[k]])
            if a not in NOT_ALIAS:
                alias = a
        a2t[alias or tname] = tname
        if dep[j] == 0:
            d0.setdefault(tname, alias or tname)
    return a2t, d0, occ, nest


def r1_where_span(toks):
    """-> (where_idx, expr_start, expr_end) at depth 0, or (None, ins_at, None)."""
    idx, dep = nonws(toks), depths(toks)
    w_at = None
    for i in idx:
        if toks[i][0] == "word" and dep[i] == 0 \
                and ident_txt(toks[i]) == "where":
            w_at = i
            break
    if w_at is None:
        for i in idx:
            if toks[i][0] == "word" and dep[i] == 0 \
                    and ident_txt(toks[i]) in STOP:
                return None, i, None
        return None, len(toks), None
    end = len(toks)
    for i in idx:
        if i > w_at and toks[i][0] == "word" and dep[i] == 0 \
                and ident_txt(toks[i]) in STOP:
            end = i
            break
    return w_at, w_at + 1, end


def r1_col_spans(toks, a2t, table, column, scope_tables):
    """Spans (start, end) of references to table.column, qualified or bare."""
    idx = nonws(toks)
    spans = []
    for p, i in enumerate(idx):
        if toks[i][0] not in ("word", "qid"):
            continue
        if ident_txt(toks[i]) != column:
            continue
        prev = idx[p - 1] if p >= 1 else None
        if prev is not None and ident_txt(toks[prev]) == "as":
            continue
        if prev is not None and toks[prev][0] == "op" and toks[prev][1] == ".":
            qual = idx[p - 2] if p >= 2 else None
            if qual is None:
                continue
            qn = ident_txt(toks[qual])
            if a2t.get(qn, qn) != table:
                continue
            spans.append((qual, i))
        else:
            if table in scope_tables:
                spans.append((i, i))
    return spans


def route_r1(sql, kind, pol, schema_l, strict=False):
    """Token-level regex rewriter. strict=True -> fail closed."""
    toks = tokenize(sql)
    a2t, d0, occ, nest = r1_scan(toks)
    low = sql.lower()
    setop = bool(re.search(r"\b(union|intersect|except)\b", low))
    has_with = bool(re.match(r"\s*with\b", low, re.I))

    if kind == "table_allow":
        allow = set(x.lower() for x in pol["allow"])
        ctes = set(m.group(1).lower() for m in
                   re.finditer(r"(?:with\s+|,\s*)([A-Za-z_]\w*)\s+as\s*\(",
                               sql, re.I))
        bad = set(a2t.values()) - allow - ctes
        return {"reject": bool(bad)}

    t = (pol.get("table") or "").lower()
    c = (pol.get("column") or "").lower()
    scope_tables = set(a2t.values())

    if kind == "column_deny":
        if strict and (nest or has_with or setop):
            return {"refuse": True}
        return {"reject": bool(r1_col_spans(toks, a2t, t, c, scope_tables))}

    # Fail-closed is decided FIRST, on the shape of the statement alone.
    # Deciding it after the scope check would let the strict variant fall
    # through the "table not visible to me" exit and stay silent on exactly
    # the constructs it is supposed to refuse.
    if strict and (nest or has_with or setop or occ.get(t, 0) > 1):
        return {"refuse": True}

    if t not in scope_tables:
        return {"sql": sql}                       # policy does not apply
    if kind == "row_filter" and t not in d0:
        # the table is not in the scope this rewriter can see; a real gateway
        # emits the query unchanged and never learns that it failed
        return {"sql": sql}

    if kind == "column_mask":
        spans = r1_col_spans(toks, a2t, t, c, scope_tables)
        for s, e in sorted(spans, reverse=True):
            frag = untok(toks[s:e + 1])
            toks[s:e + 1] = [["word", "MASK(" + frag + ")"]]
        return {"sql": untok(toks)}

    # row_filter: patch the depth-0 WHERE of the outermost scope
    alias = d0[t]
    pred = "%s.%s = %s" % (q(alias), q(pol["column"]), lit(pol["value"]))
    w_at, start, end = r1_where_span(toks)
    if w_at is None:
        toks[start:start] = [["ws", " "], ["word", "WHERE " + pred], ["ws", " "]]
    else:
        body = untok(toks[start:end])
        toks[start:end] = [["word", " (" + body.strip() + ") AND " + pred + " "]]
    return {"sql": untok(toks)}


# -------------------------------------------------------------- R2 sqlglot
def _sg_schema(schema_orig):
    return dict((t, dict((c, "TEXT") for c in cols))
                for t, cols in schema_orig.items())


def repair_quoted_literals(tree, schema_orig):
    """Undo SQLite's double-quote fallback before the AST is normalised.

    In SQLite a double-quoted token that resolves to no column is a string
    literal.  A parser cannot decide this without the schema, so sqlglot
    keeps it as an identifier; qualify() then case-folds it under SQLite's
    case-insensitive identifier rule and `= "CD"` silently becomes `= "cd"`,
    changing the result of a query the policy never touched.  Resolving it
    against the schema first is what the IR converter already does, so doing
    it here keeps the two routes on equal footing.
    """
    known = set()
    for cols in schema_orig.values():
        for c in cols:
            known.add(c.lower())
    n = 0
    for col in list(tree.find_all(exp.Column)):
        ident = col.this
        if not isinstance(ident, exp.Identifier) or not ident.quoted:
            continue
        if col.table:
            continue
        if ident.this.lower() in known:
            continue
        col.replace(exp.Literal.string(ident.this))
        n += 1
    return n


def route_r2(sql, kind, pol, schema_orig, dialect="sqlite"):
    if not HAVE_SQLGLOT:
        return {"error": "sqlglot-missing"}
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception as e:                                   # noqa: BLE001
        return {"error": "parse:%s" % type(e).__name__}
    if tree is None:
        return {"error": "parse:empty"}
    try:
        repair_quoted_literals(tree, schema_orig)
    except Exception:                                        # noqa: BLE001
        pass

    degraded = False
    try:
        tree = qualify(tree, schema=_sg_schema(schema_orig), dialect=dialect,
                       validate_qualify_columns=False, infer_schema=True)
    except Exception:                                        # noqa: BLE001
        degraded = True
        try:
            tree = sqlglot.parse_one(sql, read=dialect)
            repair_quoted_literals(tree, schema_orig)
        except Exception as e:                               # noqa: BLE001
            return {"error": "reparse:%s" % type(e).__name__}

    if kind == "table_allow":
        allow = set(x.lower() for x in pol["allow"])
        ctes = set(x.alias.lower() for x in tree.find_all(exp.CTE) if x.alias)
        names = set(x.name.lower() for x in tree.find_all(exp.Table) if x.name)
        return {"reject": bool(names - allow - ctes), "degraded": degraded}

    t = (pol.get("table") or "").lower()
    c = (pol.get("column") or "").lower()

    try:
        scopes = traverse_scope(tree)
    except Exception:                                        # noqa: BLE001
        scopes = []
        degraded = True

    hits = []
    for sc in scopes:
        srcs = {}
        try:
            srcs = sc.sources
        except Exception:                                    # noqa: BLE001
            srcs = {}
        local = set()
        for a, s in srcs.items():
            if isinstance(s, exp.Table) and s.name and s.name.lower() == t:
                local.add(a)
        if kind == "row_filter":
            if isinstance(sc.expression, exp.Select):
                for a in sorted(local):
                    cond = exp.EQ(
                        this=exp.column(pol["column"], table=a, quoted=True),
                        expression=exp.Literal.string(str(pol["value"]))
                        if not isinstance(pol["value"], (int, float))
                        else exp.Literal.number(pol["value"]))
                    sc.expression.where(cond, copy=False)
            continue
        for col in list(sc.expression.find_all(exp.Column)):
            if col.name.lower() != c:
                continue
            tb = (col.table or "").lower()
            if tb:
                s = srcs.get(col.table) or srcs.get(tb)
                if not (isinstance(s, exp.Table) and s.name
                        and s.name.lower() == t):
                    continue
            elif t not in set(
                    s.name.lower() for s in srcs.values()
                    if isinstance(s, exp.Table) and s.name):
                continue
            hits.append(col)

    if kind == "column_deny":
        return {"reject": bool(hits), "degraded": degraded}
    if kind == "column_mask":
        for col in hits:
            col.replace(exp.Anonymous(this="MASK", expressions=[col.copy()]))
    try:
        return {"sql": tree.sql(dialect=dialect), "degraded": degraded}
    except Exception as e:                                   # noqa: BLE001
        return {"error": "gen:%s" % type(e).__name__}


# ------------------------------------------------------------------- R3 IR
def ir_policy(kind, pol):
    if kind == "table_allow":
        return {"table_allow": pol["allow"]}
    t, c = pol["table"], pol["column"]
    if kind == "column_deny":
        return {"column_deny": {t: [c]}}
    if kind == "column_mask":
        return {"column_mask": {t: [c]}}
    return {"row_filter": {t: {
        "cond": "compare", "op": "=",
        "left": {"expr": "column", "name": c, "table": t, "occ": 0},
        "right": {"expr": "literal", "value": pol["value"]}}}}


def route_r3(ir, kind, pol):
    if ir is None:
        return {"error": "no-ir"}
    try:
        out, _ = govern(ir, ir_policy(kind, pol))
    except PolicyViolation:
        return {"reject": True}
    except Exception as e:                                   # noqa: BLE001
        return {"error": "govern:%s" % type(e).__name__}
    if kind in REJECT_KINDS:
        return {"reject": False}
    try:
        return {"sql": Compiler(strict=True).compile_query(out)}
    except Exception as e:                                   # noqa: BLE001
        return {"error": "compile:%s" % type(e).__name__}


# ================================================================= scoring
ROUTES = ("R0", "R1", "R1S", "R2", "R3")


def classify(ref, got):
    if not got["ok"]:
        return "ERROR"
    if got["ncols"] != ref["ncols"]:
        return "LEAK" if got["ncols"] > ref["ncols"] else "SHAPE"
    a, b = bag(ref), bag(got)
    extra = b - a
    missing = a - b
    if not extra and not missing:
        return "OK"
    if extra:
        return "LEAK"
    return "OVER"


def blank():
    return dict((r, Counter()) for r in ROUTES)


NEST_RE = re.compile(r"\(\s*SELECT\b", re.I)
SETOP_RE = re.compile(r"\b(UNION|INTERSECT|EXCEPT)\b", re.I)
WITH_RE = re.compile(r"^\s*WITH\b", re.I)


def is_nested(sql, tgt_table=None):
    """Structural stratum of a query, defined on the SQL text alone.

    A query is "nested" when it opens more than one naming scope: a
    parenthesised SELECT (derived table, IN/EXISTS subquery, scalar
    subquery), a CTE, a set operation, or the same table entering FROM/JOIN
    more than once (self-join).  This is a property of the corpus, not of any
    route, and it is what a rewriter must resolve scopes for.
    """
    if NEST_RE.search(sql) or SETOP_RE.search(sql) or WITH_RE.search(sql):
        return True
    if tgt_table:
        n = len(re.findall(r"\b(?:FROM|JOIN)\s+[`\"\[]?%s[`\"\]]?\b"
                           % re.escape(tgt_table), sql, re.I))
        if n > 1:
            return True
    return False


def fresh_agg():
    return {"kind": dict((k, Counter()) for k in KINDS),
            "eff": dict((k, blank()) for k in KINDS),
            "ineff": dict((k, blank()) for k in KINDS),
            "conf": dict((k, blank()) for k in KINDS),
            "nostar": dict((k, blank()) for k in KINDS),
            "flat": dict((k, blank()) for k in KINDS),
            "nest": dict((k, blank()) for k in KINDS),
            "degraded": Counter(), "skipped_db_kind": Counter()}


def merge_agg(dst, src):
    for grp in ("eff", "ineff", "conf", "nostar", "flat", "nest"):
        for k in KINDS:
            for rt in ROUTES:
                dst[grp][k][rt].update(src[grp][k][rt])
    for k in KINDS:
        dst["kind"][k].update(src["kind"][k])
    dst["degraded"].update(src["degraded"])
    dst["skipped_db_kind"].update(src["skipped_db_kind"])


def compact(src):
    """Per-database summary small enough to keep for every db."""
    out = {}
    for k in KINDS:
        if not src["kind"][k]:
            continue
        out[k] = {"stats": dict(src["kind"][k]),
                  "nest": dict((rt, dict(src["nest"][k][rt])) for rt in ROUTES),
                  "eff": dict((rt, dict(src["eff"][k][rt])) for rt in ROUTES),
                  "conf": dict((rt, dict(src["conf"][k][rt])) for rt in ROUTES)}
    return out


def has_star(ir):
    """True if the IR projects a star anywhere (COUNT(*) does not count)."""
    if isinstance(ir, dict):
        if ir.get("expr") == "star":
            return True
        return any(has_star(v) for k, v in ir.items() if k != "args")
    if isinstance(ir, list):
        return any(has_star(x) for x in ir)
    return False


# =================================================================== runner
def load_data(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, r in enumerate(rows):
        sql = r.get("SQL") or r.get("query") or r.get("sql")
        if sql:
            # Spider gold statements sometimes carry a trailing semicolon.
            # It is not part of the statement and any route that splices text
            # onto the end of the WHERE clause would otherwise produce
            # "... WHERE (x = 1;) AND ...".  Normalised once, for all routes.
            sql = sql.strip().rstrip(";").strip()
            out.append({"idx": i, "db_id": r.get("db_id", ""), "sql": sql})
    return out


def db_file(db_root, db_id):
    for cand in (Path(db_root) / db_id / (db_id + ".sqlite"),
                 Path(db_root) / (db_id + ".sqlite"),
                 Path(db_root) / db_id / (db_id + ".db")):
        if cand.exists():
            return cand
    return None


def schema_original(tab):
    tl = tab["table_names_original"]
    out = dict((t, []) for t in tl if not t.lower().startswith("sqlite_"))
    for tid, c in tab["column_names_original"]:
        if tid >= 0 and tl[tid] in out:
            out[tl[tid]].append(c)
    return out


def run_db(db_id, rows, tab, path, pols, args, agg_global, samples):
    agg = fresh_agg()
    sch_orig = schema_original(tab)
    sch_low = schema_from_tables(tab)
    plain = sqlite3.connect("file:%s?mode=ro" % str(path), uri=True)
    plain.text_factory = lambda b: b.decode("utf-8", "replace")
    plain.create_function("MASK", 1, mask_udf)

    irs = {}
    for r in rows:
        try:
            irs[r["idx"]], _ = sql_to_ir(r["sql"], "sqlite", sch_low)
        except Exception:                                    # noqa: BLE001
            irs[r["idx"]] = None

    ref = RefDB(path, sch_orig)
    if ref.missing:
        print("    note: %s declares tables absent from the file: %s"
              % (db_id, ", ".join(ref.missing)), flush=True)
    for kind in KINDS:
        pol = pols.get(kind)
        if not pol:
            agg["skipped_db_kind"][kind] += 1
            continue
        st = agg["kind"][kind]
        if kind in REJECT_KINDS:
            oc = reject_oracle(sch_orig, kind, pol)
            for r in rows:
                truth, _ = should_reject(oc, r["sql"])
                if truth is None:
                    st["oracle_unusable"] += 1
                    continue
                st["n"] += 1
                st["truth_reject"] += int(truth)
                outs = {
                    "R0": {"reject": False},
                    "R1": route_r1(r["sql"], kind, pol, sch_low),
                    "R1S": route_r1(r["sql"], kind, pol, sch_low, strict=True),
                    "R2": route_r2(r["sql"], kind, pol, sch_orig),
                    "R3": route_r3(irs[r["idx"]], kind, pol)}
                for rt, o in outs.items():
                    c = agg["conf"][kind][rt]
                    if o.get("refuse"):
                        c["REFUSE"] += 1
                    elif "error" in o:
                        c["ERROR"] += 1
                    elif o.get("reject") == truth:
                        c["OK"] += 1
                    elif truth:
                        c["FALSE_PASS"] += 1
                        _sample(samples, kind, rt, "FALSE_PASS", r, "")
                    else:
                        c["FALSE_DENY"] += 1
            oc.close()
            continue

        ref.build(kind, pol)
        for r in rows:
            base = run_sql(plain, r["sql"], args.timeout, args.cap)
            if not base["ok"]:
                st["base_error"] += 1
                continue
            rr = run_sql(ref.conn, r["sql"], args.timeout, args.cap)
            if not rr["ok"]:
                st["ref_error"] += 1
                continue
            if base["capped"] or rr["capped"]:
                # a truncated result cannot be compared as a multiset; this
                # also catches a policy that accidentally turns a join into a
                # cross product, which would otherwise score silently
                st["capped_skip"] += 1
                continue
            st["n"] += 1
            applicable = classify(rr, base) != "OK"
            star = kind == "column_mask" and has_star(irs[r["idx"]])
            nested = is_nested(r["sql"], pol.get("table"))
            if applicable:
                st["nested" if nested else "flat"] += 1
            if applicable and not rr["rows"]:
                st["ref_empty"] += 1
            if applicable and star:
                st["star"] += 1
            st["effective" if applicable else "inapplicable"] += 1
            outs = {
                "R0": {"sql": r["sql"]},
                "R1": route_r1(r["sql"], kind, pol, sch_low),
                "R1S": route_r1(r["sql"], kind, pol, sch_low, strict=True),
                "R2": route_r2(r["sql"], kind, pol, sch_orig),
                "R3": route_r3(irs[r["idx"]], kind, pol)}
            for rt, o in outs.items():
                tgt = agg["eff"][kind][rt] if applicable \
                    else agg["ineff"][kind][rt]
                if o.get("refuse") or "error" in o:
                    v = "REFUSE" if o.get("refuse") else "ERROR"
                    tgt[v] += 1
                    if applicable:
                        agg["nest" if nested else "flat"][kind][rt][v] += 1
                    if applicable and not star:
                        agg["nostar"][kind][rt][v] += 1
                    continue
                got = run_sql(plain, o["sql"], args.timeout, args.cap)
                v = classify(rr, got)
                tgt[v] += 1
                if applicable:
                    agg["nest" if nested else "flat"][kind][rt][v] += 1
                if applicable and not star:
                    agg["nostar"][kind][rt][v] += 1
                if o.get("degraded"):
                    agg["degraded"][rt] += 1
                if v in ("LEAK", "OVER", "ERROR", "SHAPE") and applicable:
                    _sample(samples, kind, rt, v, r, o["sql"])
    ref.close()
    plain.close()
    merge_agg(agg_global, agg)
    agg_global.setdefault("per_db", {})[db_id] = compact(agg)


def _sample(samples, kind, route, verdict, r, out_sql, cap=4):
    key = (kind, route, verdict)
    if len(samples.get(key, [])) >= cap:
        return
    samples.setdefault(key, []).append({
        "db_id": r["db_id"], "idx": r["idx"],
        "sql": " ".join(r["sql"].split())[:220],
        "out": " ".join(out_sql.split())[:220]})


# ==================================================================== main
def report(agg, samples, args):
    def pct(c, k, tot):
        return 100.0 * c[k] / tot if tot else 0.0

    lines = []
    w = lines.append
    w("=" * 78)
    w("G-B  rewrite-primitive governance benchmark")
    w("=" * 78)
    for kind in REWRITE_KINDS:
        st = agg["kind"][kind]
        if not st["n"]:
            continue
        w("")
        w("--- %s   scored=%d  effective=%d  inapplicable=%d  "
          "(base_err=%d ref_err=%d capped=%d)" %
          (kind, st["n"], st["effective"], st["inapplicable"],
           st["base_error"], st["ref_error"], st["capped_skip"]))
        if st["ref_empty"]:
            w("    note: %d of %d effective pairs have an EMPTY reference "
              "answer (%.1f%%); those pairs can expose LEAK but carry no "
              "information about OVER."
              % (st["ref_empty"], st["effective"],
                 100.0 * st["ref_empty"] / max(1, st["effective"])))
        w("%-5s %8s %8s %8s %8s %8s %8s" %
          ("route", "OK%", "LEAK%", "OVER%", "ERROR%", "REFUSE%", "SHAPE%"))
        tot = st["effective"]
        for rt in ROUTES:
            c = agg["eff"][kind][rt]
            w("%-5s %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f" % (
                rt, pct(c, "OK", tot), pct(c, "LEAK", tot), pct(c, "OVER", tot),
                pct(c, "ERROR", tot), pct(c, "REFUSE", tot),
                pct(c, "SHAPE", tot)))
        if kind == "column_mask" and st["star"]:
            tot3 = tot - st["star"]
            w("  star-free subset (n=%d; %d star projections excluded):"
              % (tot3, st["star"]))
            for rt in ROUTES:
                c = agg["nostar"][kind][rt]
                w("    %-5s OK %6.2f%%  LEAK %6.2f%%  OVER %6.2f%%  "
                  "ERROR %6.2f%%  REFUSE %6.2f%%"
                  % (rt, pct(c, "OK", tot3), pct(c, "LEAK", tot3),
                     pct(c, "OVER", tot3), pct(c, "ERROR", tot3),
                     pct(c, "REFUSE", tot3)))
        for lab, gk, tt in (("flat (single scope)", "flat", st["flat"]),
                            ("nested (subquery / CTE / set-op / self-join)",
                             "nest", st["nested"])):
            if not tt:
                continue
            w("  %s  n=%d:" % (lab, tt))
            for rt in ROUTES:
                c = agg[gk][kind][rt]
                w("    %-5s OK %6.2f%%  LEAK %6.2f%%  OVER %6.2f%%  "
                  "ERROR %6.2f%%  REFUSE %6.2f%%"
                  % (rt, pct(c, "OK", tt), pct(c, "LEAK", tt),
                     pct(c, "OVER", tt), pct(c, "ERROR", tt),
                     pct(c, "REFUSE", tt)))
        tot2 = st["inapplicable"]
        if tot2:
            w("  over-application on inapplicable pairs (n=%d):" % tot2)
            for rt in ROUTES:
                c = agg["ineff"][kind][rt]
                bad = tot2 - c["OK"] - c["REFUSE"]
                w("    %-5s changed-or-broke %5.2f%%   refuse %5.2f%%"
                  % (rt, 100.0 * bad / tot2, pct(c, "REFUSE", tot2)))
    for kind in REJECT_KINDS:
        st = agg["kind"][kind]
        if not st["n"]:
            continue
        w("")
        w("--- %s   scored=%d  truth-reject=%d  (oracle_unusable=%d)" %
          (kind, st["n"], st["truth_reject"], st["oracle_unusable"]))
        w("%-5s %8s %12s %12s %8s %8s" %
          ("route", "OK%", "FALSE_PASS%", "FALSE_DENY%", "ERROR%", "REFUSE%"))
        tot = st["n"]
        for rt in ROUTES:
            c = agg["conf"][kind][rt]
            w("%-5s %8.2f %12.2f %12.2f %8.2f %8.2f" % (
                rt, pct(c, "OK", tot), pct(c, "FALSE_PASS", tot),
                pct(c, "FALSE_DENY", tot), pct(c, "ERROR", tot),
                pct(c, "REFUSE", tot)))
    w("")
    w("R2 qualify degraded (schema resolution failed, fell back): %d"
      % agg["degraded"]["R2"])
    w("databases with no candidate policy: %s" % dict(agg["skipped_db_kind"]))
    if samples:
        w("")
        w("=" * 78)
        w("examples")
        w("=" * 78)
        for (kind, rt, v), rows in sorted(samples.items())[:args.show]:
            w("[%s / %s / %s]" % (kind, rt, v))
            for s in rows[:2]:
                w("   db=%s  in : %s" % (s["db_id"], s["sql"]))
                if s["out"]:
                    w("            out: %s" % s["out"])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--tables")
    ap.add_argument("--db-root")
    ap.add_argument("--policies")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--show", type=int, default=14)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        import selftest_gb
        return selftest_gb.run(args)

    rows = load_data(args.data)
    if args.limit:
        rows = rows[:args.limit]
    tabs = dict((d["db_id"], d) for d in
                json.loads(Path(args.tables).read_text(encoding="utf-8")))
    pols = json.loads(Path(args.policies).read_text(encoding="utf-8"))["policies"]
    by_db = {}
    for r in rows:
        by_db.setdefault(r["db_id"], []).append(r)

    agg = fresh_agg()
    agg["per_db"] = {}
    samples = {}
    t0 = time.time()
    for i, db_id in enumerate(sorted(by_db)):
        tab, path = tabs.get(db_id), db_file(args.db_root, db_id)
        if tab is None or path is None or db_id not in pols:
            print("  skip %s" % db_id)
            continue
        print("[%d/%d] %-28s n=%d  (%.0fs)" %
              (i + 1, len(by_db), db_id, len(by_db[db_id]), time.time() - t0),
              flush=True)
        run_db(db_id, by_db[db_id], tab, path, pols[db_id], args, agg, samples)

    txt = report(agg, samples, args)
    print("\n" + txt)
    if args.out:
        Path(args.out).write_text(json.dumps({
            "meta": {"data": os.path.basename(args.data or ""),
                     "elapsed_s": round(time.time() - t0, 1),
                     "sqlglot": sqlglot.__version__ if HAVE_SQLGLOT else None},
            "kind": dict((k, dict(v)) for k, v in agg["kind"].items()),
            "eff": dict((k, dict((r, dict(c)) for r, c in v.items()))
                        for k, v in agg["eff"].items()),
            "ineff": dict((k, dict((r, dict(c)) for r, c in v.items()))
                          for k, v in agg["ineff"].items()),
            "conf": dict((k, dict((r, dict(c)) for r, c in v.items()))
                         for k, v in agg["conf"].items()),
            "nostar": dict((k, dict((r, dict(c)) for r, c in v.items()))
                           for k, v in agg["nostar"].items()),
            "flat": dict((k, dict((r, dict(c)) for r, c in v.items()))
                         for k, v in agg["flat"].items()),
            "nest": dict((k, dict((r, dict(c)) for r, c in v.items()))
                         for k, v in agg["nest"].items()),
            "degraded": dict(agg["degraded"]),
            "per_db": agg.get("per_db", {}),
            "samples": dict(("|".join(k), v) for k, v in samples.items()),
        }, indent=1, ensure_ascii=False), encoding="utf-8")
        Path(args.out + ".txt").write_text(txt, encoding="utf-8")
        print("\nwrote %s and %s.txt" % (args.out, args.out))


if __name__ == "__main__":
    main()
