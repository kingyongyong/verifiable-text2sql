"""Quantify the double-quoted-literal artifact in the gold IR corpus.

SQLite (and Spider's gold SQL) uses "..." for string literals, which ANSI
SQL reserves for identifiers. If sql_to_ir resolves them as identifiers,
the gold IR ends up with column references to columns that do not exist.

This script counts, per corpus, how many records contain a column node
whose name is not in the database schema, and reports how much of the
IR-side training data is affected.

  python diag_quoted_lit.py --cov cov_spider_train_l4.json \
      --tables $DATA/spider/tables.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def schema_cols(tables_paths):
    """db_id -> set of lowercased column names."""
    out = {}
    for p in tables_paths:
        for db in json.loads(Path(p).read_text(encoding="utf-8")):
            cols = set()
            for _, c in db.get("column_names_original", []):
                if c and c != "*":
                    cols.add(str(c).lower())
            out[db["db_id"]] = cols
    return out


def walk_columns(node, hits):
    if isinstance(node, dict):
        if node.get("expr") == "column":
            hits.append(node)
        for v in node.values():
            walk_columns(v, hits)
    elif isinstance(node, list):
        for x in node:
            walk_columns(x, hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", nargs="+", required=True,
                    help="cov_*.json (gold) or preds_*.jsonl (model output)")
    ap.add_argument("--pred-key", default="pred",
                    help="field holding the IR when scanning preds_*.jsonl")
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--show", type=int, default=8)
    args = ap.parse_args()

    cols = schema_cols(args.tables)

    grand = Counter()
    for cov in args.cov:
        raw = Path(cov).read_text(encoding="utf-8")
        if cov.endswith(".jsonl"):
            rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
        else:
            rows = json.loads(raw)
        recs = []
        for r in rows:
            ir = r.get("ir")
            if ir is None:
                v = r.get(args.pred_key)
                if isinstance(v, str):
                    try:
                        ir = json.loads(v)
                    except Exception:
                        ir = None
                elif isinstance(v, dict):
                    ir = v
            if ir:
                recs.append({"db_id": r.get("db_id"), "ir": ir,
                             "sql": r.get("sql") or r.get("gold_sql")
                             or r.get("pred_sql") or ""})
        n_bad = n_quoted = 0
        names = Counter()
        per_db = Counter()
        ex = []
        for r in recs:
            db = r.get("db_id")
            known = cols.get(db)
            if known is None:
                continue
            hits = []
            walk_columns(r["ir"], hits)
            bad = [h for h in hits
                   if str(h.get("name", "")).lower() not in known
                   and str(h.get("name", "")) != "*"]
            q = [h for h in hits if h.get("quoted")]
            if q:
                n_quoted += 1
            if bad:
                n_bad += 1
                per_db[db] += 1
                for h in bad:
                    names[str(h.get("name"))[:40]] += 1
                if len(ex) < args.show:
                    ex.append((db, [str(h.get("name"))[:30] for h in bad][:3],
                               (r.get("sql") or "")[:110]))
        tot = len(recs) or 1
        print("=" * 74)
        print("%s   N=%d" % (Path(cov).name, len(recs)))
        print("=" * 74)
        print("  records with a column not in schema : %5d  (%5.2f%%)"
              % (n_bad, n_bad / tot * 100))
        print("  records with a quoted column node   : %5d  (%5.2f%%)"
              % (n_quoted, n_quoted / tot * 100))
        if names:
            print("  top phantom column names:")
            for k, v in names.most_common(10):
                print("      %-42s %5d" % (k, v))
            print("  most affected dbs:", dict(per_db.most_common(6)))
            print("  examples:")
            for db, nm, sql in ex[:args.show]:
                print("      [%s] %s" % (db, nm))
                print("          %s" % " ".join(sql.split()))
        grand["bad"] += n_bad
        grand["n"] += len(recs)
        print()

    print("=" * 74)
    print("TOTAL affected %d / %d = %.2f%%"
          % (grand["bad"], grand["n"], grand["bad"] / (grand["n"] or 1) * 100))
    print("=" * 74)


if __name__ == "__main__":
    main()
