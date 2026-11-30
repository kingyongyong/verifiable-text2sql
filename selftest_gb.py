"""Synthetic fixture for govern_bench_rw.py --selftest.

Builds a small database that carries the structural cases the routes have to
survive: a column name containing a space, aliases, a self-join, an IN
subquery, a CTE, a set operation, a top-level OR, GROUP BY/HAVING, ORDER
BY/LIMIT, a predicate on the masked column, and one query that never touches
the governed table.  No corpus needed, so this runs anywhere.
"""
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

TABLES = [{
    "db_id": "demo",
    "table_names_original": ["staff", "sales", "dept_ref"],
    "table_names": ["staff", "sales", "dept_ref"],
    "column_names_original": [
        [-1, "*"],
        [0, "id"], [0, "full name"], [0, "dept"], [0, "phone"],
        [1, "sid"], [1, "staff_id"], [1, "amt"], [1, "region"],
        [2, "dept"], [2, "head"]],
    "column_names": [[-1, "*"], [0, "id"], [0, "full name"], [0, "dept"],
                     [0, "phone"], [1, "sid"], [1, "staff_id"], [1, "amt"],
                     [1, "region"], [2, "dept"], [2, "head"]],
    "column_types": ["text"] * 11,
    "primary_keys": [1, 5], "foreign_keys": [],
}]

QUERIES = [
    'SELECT "full name" FROM staff',
    'SELECT T1."full name", T1.phone FROM staff AS T1',
    'SELECT T1.id, T2.amt FROM staff AS T1 JOIN sales AS T2 '
    'ON T1.id = T2.staff_id',
    'SELECT T1.id, T2.id FROM staff AS T1 JOIN staff AS T2 '
    'ON T2.id = T1.id + 3',
    'SELECT sid FROM sales WHERE staff_id IN (SELECT id FROM staff)',
    'WITH x AS (SELECT id, phone FROM staff) SELECT phone FROM x',
    "SELECT id FROM staff WHERE dept = 'B' OR dept = 'C'",
    'SELECT dept, COUNT(*) FROM staff GROUP BY dept',
    'SELECT id FROM staff ORDER BY id LIMIT 5',
    'SELECT head FROM dept_ref',
    'SELECT region FROM sales UNION SELECT "full name" FROM staff',
    "SELECT id FROM staff WHERE phone = 'p001'",
    'SELECT T1.dept, COUNT(*) FROM staff AS T1 GROUP BY T1.dept '
    'HAVING COUNT(*) > 1',
    'SELECT * FROM staff',
    'SELECT phone, COUNT(*) FROM staff GROUP BY phone',
]

POLICIES = {"meta": {"rule_version": "selftest"}, "policies": {"demo": {
    "n_queries": len(QUERIES),
    "row_filter": {"table": "staff", "column": "dept", "value": "A",
                   "value_is_text": True, "row_coverage": 0.4},
    "column_mask": {"table": "staff", "column": "phone"},
    "column_deny": {"table": "staff", "column": "phone"},
    "table_allow": {"denied_table": "sales",
                    "allow": ["staff", "dept_ref"]}}}}


def build(root):
    root = Path(root)
    dbdir = root / "db" / "demo"
    dbdir.mkdir(parents=True, exist_ok=True)
    p = dbdir / "demo.sqlite"
    if p.exists():
        p.unlink()
    c = sqlite3.connect(str(p))
    c.execute('CREATE TABLE staff (id INTEGER, "full name" TEXT, '
              'dept TEXT, phone TEXT)')
    c.execute('CREATE TABLE sales (sid INTEGER, staff_id INTEGER, '
              'amt REAL, region TEXT)')
    c.execute('CREATE TABLE dept_ref (dept TEXT, head TEXT)')
    staff = [(i, "name%02d" % i, "ABC"[i % 3], "p%03d" % i)
             for i in range(1, 22)]
    c.executemany("INSERT INTO staff VALUES (?,?,?,?)", staff)
    c.executemany("INSERT INTO sales VALUES (?,?,?,?)",
                  [(100 + i, i, 10.0 * i, "R%d" % (i % 4))
                   for i in range(1, 22)])
    c.executemany("INSERT INTO dept_ref VALUES (?,?)",
                  [("A", "ha"), ("B", "hb"), ("C", "hc")])
    c.commit()
    c.close()

    (root / "tables.json").write_text(json.dumps(TABLES), encoding="utf-8")
    (root / "data.json").write_text(json.dumps(
        [{"db_id": "demo", "SQL": s} for s in QUERIES]), encoding="utf-8")
    (root / "policies.json").write_text(json.dumps(POLICIES), encoding="utf-8")
    return root


def run(args):
    import govern_bench_rw as G
    root = build(tempfile.mkdtemp(prefix="gb_selftest_"))
    print("fixture at %s\n" % root)
    rows = G.load_data(str(root / "data.json"))
    tab = TABLES[0]
    path = root / "db" / "demo" / "demo.sqlite"
    agg = G.fresh_agg()
    agg["per_db"] = {}
    samples = {}
    args.timeout, args.cap = 20.0, 20000
    args.show = 40
    G.run_db("demo", rows, tab, path, POLICIES["policies"]["demo"],
             args, agg, samples)
    print(G.report(agg, samples, args))

    print("\n" + "=" * 78)
    print("per-query verdicts (row_filter / column_mask)")
    print("=" * 78)
    detail(rows, tab, path, agg)
    return 0


def detail(rows, tab, path, agg):
    import govern_bench_rw as G
    sch_orig = G.schema_original(tab)
    sch_low = {}
    for t, cs in sch_orig.items():
        sch_low[t.lower()] = [c.lower() for c in cs]
    plain = sqlite3.connect("file:%s?mode=ro" % str(path), uri=True)
    plain.create_function("MASK", 1, G.mask_udf)
    ref = G.RefDB(path, sch_orig)
    for kind in G.REWRITE_KINDS:
        pol = POLICIES["policies"]["demo"][kind]
        ref.build(kind, pol)
        print("\n[%s]" % kind)
        print("%-3s %-9s %s" % ("#", "eff", "  ".join(
            "%-6s" % r for r in G.ROUTES)))
        for r in rows:
            base = G.run_sql(plain, r["sql"])
            rr = G.run_sql(ref.conn, r["sql"])
            if not (base["ok"] and rr["ok"]):
                print("%-3d skipped" % r["idx"])
                continue
            eff = G.classify(rr, base) != "OK"
            try:
                ir, _ = G.sql_to_ir(r["sql"], "sqlite", sch_low)
            except Exception:                                # noqa: BLE001
                ir = None
            outs = {"R0": {"sql": r["sql"]},
                    "R1": G.route_r1(r["sql"], kind, pol, sch_low),
                    "R1S": G.route_r1(r["sql"], kind, pol, sch_low, True),
                    "R2": G.route_r2(r["sql"], kind, pol, sch_orig),
                    "R3": G.route_r3(ir, kind, pol)}
            vs = []
            for rt in G.ROUTES:
                o = outs[rt]
                if o.get("refuse"):
                    vs.append("REFUSE")
                elif "error" in o:
                    vs.append("ERR")
                else:
                    vs.append(G.classify(rr, G.run_sql(plain, o["sql"])))
            print("%-3d %-9s %s   %s" % (
                r["idx"], "eff" if eff else "-",
                "  ".join("%-6s" % v for v in vs),
                " ".join(r["sql"].split())[:56]))
    ref.close()
    plain.close()
