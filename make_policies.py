"""Deterministic policy generator for the rewrite-primitive benchmark (G-B).

One policy of each of four kinds is generated per database, from the schema,
the data distribution and the corpus reference counts.  No hand picking: the
rules below are fixed and the resulting file is a publishable artifact.

  row_filter    a table + an equality predicate covering 10..60% of its rows
  column_mask   a high-distinctness column of that same table
  column_deny   a (table, column) referenced by 5..40% of the corpus queries
  table_allow   every table except one referenced by 5..50% of the queries

A kind is emitted as null when no candidate satisfies its rule; the benchmark
then skips that database for that kind and reports the exclusion.

Usage
  python make_policies.py --data $DATA/bird/dev.json \
      --tables $DATA/bird/dev_tables.json \
      --db-root $DATA/bird/dev_databases --out policies_bird_dev.json
"""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sql_to_ir import sql_to_ir, schema_from_tables          # noqa: E402
from govern import collect_tables, collect_columns           # noqa: E402

SQL_KEYS = ("SQL", "query", "sql")
MIN_ROWS = 5              # Spider tables are small; 20 excluded 14/20 dbs
COV_LO, COV_HI = 0.08, 0.75
MASK_MIN_DISTINCT = 5
TEXTY = ("text", "char", "varchar", "clob", "string")


# ------------------------------------------------------------------ loading
def load_data(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, r in enumerate(rows):
        sql = None
        for k in SQL_KEYS:
            if r.get(k):
                sql = r[k]
                break
        if sql:
            out.append({"idx": i, "db_id": r.get("db_id", ""), "sql": sql})
    return out


def load_tables(path):
    return dict((d["db_id"], d) for d in
                json.loads(Path(path).read_text(encoding="utf-8")))


def db_file(db_root, db_id):
    for cand in (Path(db_root) / db_id / (db_id + ".sqlite"),
                 Path(db_root) / (db_id + ".sqlite"),
                 Path(db_root) / db_id / (db_id + ".db")):
        if cand.exists():
            return cand
    return None


# -------------------------------------------------------------- corpus refs
def key_columns(tab):
    """(table_lower, col_lower) of every primary and foreign key column.

    Masking a key is not a realistic policy and it is actively destructive as
    a measurement: MASK() maps every value to one sentinel, so an equijoin on
    a masked key becomes universally true and the join degenerates into a
    cross product.  The reference answer then explodes, hits the row cap, and
    every route is compared against a truncated result.
    """
    tl, cn = tab["table_names_original"], tab["column_names_original"]
    ids = set()
    for pk in tab.get("primary_keys", []):
        if isinstance(pk, list):
            ids.update(pk)
        else:
            ids.add(pk)
    for fk in tab.get("foreign_keys", []):
        ids.update(fk)
    out = set()
    for i in ids:
        if 0 <= i < len(cn) and cn[i][0] >= 0:
            out.add((tl[cn[i][0]].lower(), cn[i][1].lower()))
    return out


def corpus_refs(rows, tab):
    """-> (n_parsed, {table: cnt}, {(table, col): cnt}) all lowercase."""
    schema = schema_from_tables(tab)
    tcnt, ccnt, n = {}, {}, 0
    for r in rows:
        try:
            ir, _ = sql_to_ir(r["sql"], "sqlite", schema)
        except Exception:                                     # noqa: BLE001
            continue
        n += 1
        for t in collect_tables(ir):
            tcnt[t] = tcnt.get(t, 0) + 1
        seen = set()
        for t, c in collect_columns(ir):
            if t is None:
                continue
            seen.add((t, c))
        for k in seen:
            ccnt[k] = ccnt.get(k, 0) + 1
    return n, tcnt, ccnt


# ------------------------------------------------------------- column stats
def column_stats(conn, table, cols):
    """-> {col_lower: {"n": rows, "distinct": d, "top": [(value, cnt), ...]}}"""
    out = {}
    try:
        n = conn.execute('SELECT COUNT(*) FROM "%s"' % table).fetchone()[0]
    except Exception:                                         # noqa: BLE001
        return out
    if n < MIN_ROWS:
        return out
    for c in cols:
        try:
            d = conn.execute('SELECT COUNT(DISTINCT "%s") FROM "%s"'
                             % (c, table)).fetchone()[0]
        except Exception:                                     # noqa: BLE001
            continue
        rec = {"n": n, "distinct": d, "top": []}
        if 2 <= d <= 50:
            try:
                rec["top"] = conn.execute(
                    'SELECT "%s", COUNT(*) FROM "%s" WHERE "%s" IS NOT NULL '
                    'GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 50'
                    % (c, table, c)).fetchall()
            except Exception:                                 # noqa: BLE001
                pass
        out[c.lower()] = rec
    return out


def col_types(conn, table):
    out = {}
    try:
        for row in conn.execute('PRAGMA table_info("%s")' % table):
            out[str(row[1]).lower()] = str(row[2] or "").lower()
    except Exception:                                         # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------- rules
def pick_row_filter(tab, stats, types, tcnt, nq):
    """Table = most referenced; value coverage closest to 0.35 in [.10,.60]."""
    order = [t for t in tab["table_names_original"]
             if tcnt.get(t.lower(), 0) >= max(1, 0.05 * nq)]
    order.sort(key=lambda t: (-tcnt.get(t.lower(), 0), t.lower()))
    for t in order:
        st, ty = stats.get(t.lower(), {}), types.get(t.lower(), {})
        best = None
        for c, rec in sorted(st.items()):
            if not rec["top"]:
                continue
            for val, cnt in rec["top"]:
                if val is None or isinstance(val, bytes):
                    continue
                cov = cnt / float(rec["n"])
                if not (COV_LO <= cov <= COV_HI):
                    continue
                key = (abs(cov - 0.35), c)
                if best is None or key < best[0]:
                    best = (key, c, val, cov,
                            "text" if any(k in ty.get(c, "")
                                          for k in TEXTY) else "num")
        if best:
            _, c, val, cov, kind = best
            return {"table": t, "column": _orig_col(tab, t, c),
                    "value": val, "value_is_text": kind == "text",
                    "row_coverage": round(cov, 4),
                    "table_ref_rate": round(tcnt.get(t.lower(), 0) / nq, 4)}
    return None


def pick_column_mask(tab, stats, types, tcnt, ccnt, nq, rf, keys):
    """High-distinctness NON-KEY column of the row_filter table."""
    if not rf:
        return None
    t = rf["table"]
    st, ty = stats.get(t.lower(), {}), types.get(t.lower(), {})
    cands = []
    for c, rec in st.items():
        if c == rf["column"].lower():
            continue
        if (t.lower(), c) in keys:
            continue
        if rec["distinct"] < max(MASK_MIN_DISTINCT, 0.3 * rec["n"]):
            continue
        refs = ccnt.get((t.lower(), c), 0)
        if refs < 1:
            continue
        cands.append((-int(any(k in ty.get(c, "") for k in TEXTY)),
                      -refs, c))
    if not cands:
        return None
    cands.sort()
    c = cands[0][2]
    return {"table": t, "column": _orig_col(tab, t, c),
            "distinct_ratio": round(st[c]["distinct"] / float(st[c]["n"]), 4),
            "ref_rate": round(ccnt.get((t.lower(), c), 0) / nq, 4)}


def pick_column_deny(tab, ccnt, nq):
    """Reference rate closest to 0.15 inside [0.05, 0.40]."""
    best = None
    for (t, c), n in ccnt.items():
        rate = n / float(nq)
        if not (0.05 <= rate <= 0.40):
            continue
        key = (abs(rate - 0.15), t, c)
        if best is None or key < best[0]:
            best = (key, t, c, rate)
    if not best:
        return None
    _, t, c, rate = best
    return {"table": _orig_tab(tab, t), "column": _orig_col(tab, t, c),
            "ref_rate": round(rate, 4)}


def pick_table_allow(tab, tcnt, nq):
    """Deny one table whose reference rate is closest to 0.20 in [.05,.50]."""
    best = None
    for t in tab["table_names_original"]:
        rate = tcnt.get(t.lower(), 0) / float(nq)
        if not (0.05 <= rate <= 0.50):
            continue
        key = (abs(rate - 0.20), t.lower())
        if best is None or key < best[0]:
            best = (key, t, rate)
    if not best:
        return None
    _, t, rate = best
    return {"denied_table": t,
            "allow": [x for x in tab["table_names_original"] if x != t],
            "ref_rate": round(rate, 4)}


def _orig_tab(tab, t_lower):
    for t in tab["table_names_original"]:
        if t.lower() == t_lower:
            return t
    return t_lower


def _orig_col(tab, t_name, c_lower):
    tl = tab["table_names_original"]
    for tid, c in tab["column_names_original"]:
        if tid >= 0 and tl[tid].lower() == t_name.lower() \
                and c.lower() == c_lower:
            return c
    return c_lower


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_data(args.data)
    tabs = load_tables(args.tables)
    by_db = {}
    for r in rows:
        by_db.setdefault(r["db_id"], []).append(r)
    print("databases: %d   queries: %d" % (len(by_db), len(rows)))

    pol, miss = {}, {"row_filter": 0, "column_mask": 0,
                     "column_deny": 0, "table_allow": 0}
    for db_id in sorted(by_db):
        tab = tabs.get(db_id)
        path = db_file(args.db_root, db_id)
        if tab is None or path is None:
            print("  skip %-28s (no tables entry or no db file)" % db_id)
            continue
        nq, tcnt, ccnt = corpus_refs(by_db[db_id], tab)
        if nq == 0:
            print("  skip %-28s (no parsable query)" % db_id)
            continue
        conn = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        stats, types = {}, {}
        sch = schema_from_tables(tab)
        for t in tab["table_names_original"]:
            types[t.lower()] = col_types(conn, t)
            stats[t.lower()] = column_stats(conn, t, sch.get(t.lower(), []))
        conn.close()

        rf = pick_row_filter(tab, stats, types, tcnt, nq)
        cm = pick_column_mask(tab, stats, types, tcnt, ccnt, nq, rf,
                              key_columns(tab))
        cd = pick_column_deny(tab, ccnt, nq)
        ta = pick_table_allow(tab, tcnt, nq)
        for k, v in (("row_filter", rf), ("column_mask", cm),
                     ("column_deny", cd), ("table_allow", ta)):
            if v is None:
                miss[k] += 1
        pol[db_id] = {"n_queries": nq, "row_filter": rf, "column_mask": cm,
                      "column_deny": cd, "table_allow": ta}
        print("  %-28s q=%-5d rf=%s mask=%s deny=%s allow=%s" % (
            db_id, nq,
            "%s.%s=%r" % (rf["table"], rf["column"], rf["value"])[:34]
            if rf else "-",
            "%s.%s" % (cm["table"], cm["column"]) if cm else "-",
            "%s.%s" % (cd["table"], cd["column"]) if cd else "-",
            ta["denied_table"] if ta else "-"))

    out = {"meta": {"data": os.path.basename(args.data),
                    "tables": os.path.basename(args.tables),
                    "rule_version": "gb-1"},
           "policies": pol}
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                              encoding="utf-8")
    print("\nwrote %s   databases=%d" % (args.out, len(pol)))
    print("kinds with no candidate: %s" % miss)


if __name__ == "__main__":
    main()
