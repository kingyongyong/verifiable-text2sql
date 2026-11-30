"""IR-level policy injection (moat #2 evidence).

Four policy kinds: table allow-list / column deny-list / column mask /
row-level filter. All implemented as recursive IR tree transforms that
run BEFORE compilation to SQL.

ASCII-only on purpose: the source is transmitted through terminals.
"""
import copy


class PolicyViolation(Exception):
    pass


# ---------------------------------------------------------------- walkers
def walk_queries(q, fn):
    """Call fn(q) on every SELECT scope: CTEs, subqueries, set_op operands."""
    if not isinstance(q, dict):
        return
    if q.get("set_op"):
        for sub in q["set_op"].get("operands") or []:
            walk_queries(sub, fn)
        return
    for cte in q.get("with") or []:
        walk_queries(cte.get("query"), fn)
    _walk_node(q.get("from"), fn)
    for key in ("select", "where", "having", "group_by", "order_by"):
        _walk_node(q.get(key), fn)
    fn(q)


# Nested SELECT scopes hide under two different key names in this IR:
#   "query"    -> expr:subquery, source:subquery, with[].query
#   "subquery" -> cond:in, cond:exists
# Missing either one silently defeats every policy. See NEG4/NEG5.
NESTED_KEYS = ("query", "subquery")


def _walk_node(n, fn):
    """Descend into any node; recurse into nested queries via walk_queries."""
    if isinstance(n, dict):
        for nk in NESTED_KEYS:
            if isinstance(n.get(nk), dict):
                walk_queries(n[nk], fn)
        for k, v in n.items():
            if k not in NESTED_KEYS:
                _walk_node(v, fn)
    elif isinstance(n, list):
        for x in n:
            _walk_node(x, fn)


# ---------------------------------------------------------------- collect
def collect_tables(ir):
    """Real table names (lowercased) referenced anywhere. CTE names excluded."""
    found = set()
    cte_names = set()

    def scan_q(q):
        if not isinstance(q, dict):
            return
        if q.get("set_op"):
            for sub in q["set_op"].get("operands") or []:
                scan_q(sub)
            return
        for cte in q.get("with") or []:
            cte_names.add(str(cte.get("name", "")).lower())
            scan_q(cte.get("query"))
        scan_any(q.get("from"))
        for k in ("select", "where", "having", "group_by", "order_by"):
            scan_any(q.get(k))

    def scan_any(n):
        if isinstance(n, dict):
            if n.get("source") == "table":
                found.add(str(n["name"]).lower())
            for nk in NESTED_KEYS:
                if isinstance(n.get(nk), dict):
                    scan_q(n[nk])
            for k, v in n.items():
                if k not in NESTED_KEYS:
                    scan_any(v)
        elif isinstance(n, list):
            for x in n:
                scan_any(x)

    scan_q(ir)
    return found - cte_names


def collect_columns(ir):
    """Set of (table_lower_or_None, column_lower) for every column node."""
    out = set()

    def scan(n):
        if isinstance(n, dict):
            if n.get("expr") == "column":
                t = n.get("table")
                out.add((str(t).lower() if t else None,
                         str(n["name"]).lower()))
            for v in n.values():
                scan(v)
        elif isinstance(n, list):
            for x in n:
                scan(x)

    scan(ir)
    return out


# ------------------------------------------------------------- transforms
def enforce_table_allow(ir, allow):
    allow = set(t.lower() for t in allow)
    bad = collect_tables(ir) - allow
    if bad:
        raise PolicyViolation("table not allowed: %s" % sorted(bad))
    return ir


def enforce_column_deny(ir, deny):
    """Reject a query that references a denied column.

    A column whose owning table could not be resolved (a bare name that is
    ambiguous across the schema) must be treated as a hit whenever its name
    matches a denied column: a deny rule that stays silent under ambiguity
    fails open, which is the one direction a reject policy must never fail in.
    """
    dn = set((t.lower(), c.lower()) for t, cs in deny.items() for c in cs)
    names = set(c for _, c in dn)
    for t, c in collect_columns(ir):
        if t is not None and (t, c) in dn:
            raise PolicyViolation("column denied: %s.%s" % (t, c))
        if t is None and c in names:
            raise PolicyViolation("column denied (table unresolved): %s" % c)
    return ir


def _is_masked_col(v, mask):
    return (isinstance(v, dict) and v.get("expr") == "column"
            and v.get("table") is not None
            and (str(v["table"]).lower(), str(v["name"]).lower()) in mask)


def apply_column_mask(ir, mask):
    """Wrap matching column nodes into func MASK(col). Mutates in place.

    A projection carries its output name in "as"; a bare column projection
    gets its name implicitly from the column.  Wrapping it would therefore
    silently rename the derived column and break any outer scope that refers
    to it by name (CTE / FROM subquery).  So projections keep their name.
    """
    mk = set((t.lower(), c.lower()) for t, cs in mask.items() for c in cs)
    count = [0]

    def wrap(v):
        count[0] += 1
        inner = dict((k, x) for k, x in v.items() if k != "as")
        return {"expr": "func", "name": "MASK", "args": [inner]}

    def do_item(item):
        """A select-list element, in either the wrapped or the flat shape."""
        if isinstance(item, dict) and _is_masked_col(item.get("expr"), mk):
            nm = item.get("as") or item["expr"].get("name")
            item["expr"] = wrap(item["expr"])
            if nm:
                item["as"] = nm
            return None
        if _is_masked_col(item, mk):
            nm = item.get("as") or item.get("name")
            out = wrap(item)
            if nm:
                out["as"] = nm
            return out
        scan(item)
        return None

    def scan(n):
        if isinstance(n, dict):
            for k, v in list(n.items()):
                if k == "select" and isinstance(v, list):
                    for i, it in enumerate(v):
                        rep = do_item(it)
                        if rep is not None:
                            v[i] = rep
                elif _is_masked_col(v, mk):
                    n[k] = wrap(v)
                else:
                    scan(v)
        elif isinstance(n, list):
            for i, v in enumerate(n):
                if _is_masked_col(v, mk):
                    n[i] = wrap(v)
                else:
                    scan(v)

    scan(ir)
    return ir, count[0]


def _direct_table_occs(q):
    """table_lower -> occurrence count in this scope's FROM.

    A self-join puts the same table in the scope twice; one predicate only
    constrains occ 0 and leaves the second copy wide open.
    """
    got = {}

    def s(src):
        if not isinstance(src, dict):
            return
        k = src.get("source")
        if k == "table":
            nm = str(src["name"]).lower()
            got[nm] = got.get(nm, 0) + 1
        elif k == "join":
            s(src.get("left"))
            s(src.get("right"))

    s(q.get("from"))
    return got


def _retarget_occ(node, table, occ):
    """Deep-copy a predicate, pinning its column refs to a given occurrence."""
    node = copy.deepcopy(node)

    def scan(n):
        if isinstance(n, dict):
            if (n.get("expr") == "column" and n.get("table") is not None
                    and str(n["table"]).lower() == table):
                n["occ"] = occ
            for v in n.values():
                scan(v)
        elif isinstance(n, list):
            for x in n:
                scan(x)

    scan(node)
    return node


def apply_row_filter(ir, filters):
    """AND a row predicate into every scope that directly FROMs the table."""
    fl = dict((t.lower(), c) for t, c in filters.items())
    count = [0]

    def inject(q):
        if q.get("set_op"):
            return
        occs = _direct_table_occs(q)
        for t in sorted(set(occs) & set(fl)):
            for i in range(occs[t]):
                cond = _retarget_occ(fl[t], t, i)
                if q.get("where"):
                    q["where"] = {"cond": "and",
                                  "operands": [q["where"], cond]}
                else:
                    q["where"] = cond
                count[0] += 1

    walk_queries(ir, inject)
    return ir, count[0]


def govern(ir, policy):
    """Apply the whole policy. Raises PolicyViolation on deny rules."""
    ir = copy.deepcopy(ir)
    if policy.get("table_allow"):
        enforce_table_allow(ir, policy["table_allow"])
    enforce_column_deny(ir, policy.get("column_deny") or {})
    ir, n_mask = apply_column_mask(ir, policy.get("column_mask") or {})
    ir, n_row = apply_row_filter(ir, policy.get("row_filter") or {})
    return ir, {"masked": n_mask, "filtered_scopes": n_row}
