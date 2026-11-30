"""Three-route comparison for policy enforcement completeness.

Question under test: "which real tables does this query reference?"
This single primitive is what every table-level policy (allow-list,
row-level security, audit) is built on. If a route misses a table,
the policy silently does not apply to it.

Routes
  R1 regex      -- what a gateway layer actually deploys
  R2 sqlglot    -- best case for the SQL-generation route (PICARD-style)
  R3 IR walk    -- this work

Reference set = R2 (a mature parser) union R3, minus CTE names.
A route is scored by how much of the reference it recovers.

Usage
  python govern_bench.py cov_bird_train_l4.json cov_spider_train_l4.json ...
  python govern_bench.py --preds $OUT/preds_b_s42.jsonl --pred-key pred_sql
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from govern import collect_tables  # noqa: E402

try:
    import sqlglot
    from sqlglot import exp
    HAVE_SQLGLOT = True
except ImportError:
    HAVE_SQLGLOT = False


# ------------------------------------------------------------------ R1
# A deliberately reasonable regex, not a straw man: handles FROM/JOIN,
# backticks, double quotes, brackets, schema-qualified names, aliases.
TBL = r'(?:`[^`]+`|"[^"]+"|\[[^\]]+\]|[A-Za-z_][\w$]*)'
R1_PAT = re.compile(
    r'\b(?:FROM|JOIN)\s+(' + TBL + r'(?:\s*\.\s*' + TBL + r')?)',
    re.IGNORECASE)
R1_CTE = re.compile(r'\bWITH\s+(?:RECURSIVE\s+)?(' + TBL + r')\s+AS\s*\(',
                    re.IGNORECASE)
R1_CTE_MORE = re.compile(r',\s*(' + TBL + r')\s+AS\s*\(', re.IGNORECASE)


def _unquote(s):
    s = s.strip()
    if len(s) > 1 and s[0] in '`"[' :
        s = s[1:-1]
    return s.strip().lower()


def route_regex(sql):
    names = set()
    for m in R1_PAT.finditer(sql):
        raw = m.group(1)
        part = raw.split(".")[-1] if "." in raw else raw
        names.add(_unquote(part))
    ctes = set()
    for pat in (R1_CTE, R1_CTE_MORE):
        for m in pat.finditer(sql):
            ctes.add(_unquote(m.group(1)))
    return names - ctes


# ------------------------------------------------------------------ R2
def route_sqlglot(sql, dialect=None):
    """Returns (tables, error_or_None)."""
    if not HAVE_SQLGLOT:
        return set(), "sqlglot-missing"
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception as e:  # noqa: BLE001
        return set(), "%s" % type(e).__name__
    if tree is None:
        return set(), "EmptyParse"
    ctes = set()
    for cte in tree.find_all(exp.CTE):
        if cte.alias:
            ctes.add(cte.alias.lower())
    names = set()
    for t in tree.find_all(exp.Table):
        if t.name:
            names.add(t.name.lower())
    return names - ctes, None


# ------------------------------------------------------------------ R3
def route_ir(ir):
    try:
        return collect_tables(ir), None
    except Exception as e:  # noqa: BLE001
        return set(), "%s" % type(e).__name__


# ------------------------------------------------------------------ main
def load_records(paths, pred_key):
    recs = []
    for p in paths:
        txt = Path(p).read_text(encoding="utf-8")
        if p.endswith(".jsonl"):
            rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
        else:
            rows = json.loads(txt)
        for r in rows:
            sql = r.get(pred_key) or r.get("sql") or r.get("gold_sql")
            ir = r.get("ir") or r.get("pred_ir")
            if sql:
                recs.append({"db_id": r.get("db_id"), "sql": sql, "ir": ir})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pred-key", default="sql")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dialects", default="sqlite,mysql,postgres,tsql")
    ap.add_argument("--show", type=int, default=8,
                    help="print N examples where regex misses a table")
    args = ap.parse_args()

    recs = load_records(args.files, args.pred_key)
    if args.limit:
        recs = recs[:args.limit]
    print("loaded %d records from %d file(s)" % (len(recs), len(args.files)))

    trunc = sum(1 for r in recs if len(r["sql"]) == 200)
    if trunc > 20:
        print("WARNING: %d records have sql of exactly 200 chars; the corpus "
              "may be truncated. Table extraction results are unreliable."
              % trunc)

    n_ir = sum(1 for r in recs if r["ir"])
    print("records carrying an IR: %d" % n_ir)

    stat = {"n": 0, "ref": 0,
            "r1_hit": 0, "r1_miss": 0, "r1_extra": 0, "r1_perfect": 0,
            "r2_hit": 0, "r2_miss": 0, "r2_extra": 0, "r2_perfect": 0,
            "r2_fail": 0,
            "r3_hit": 0, "r3_miss": 0, "r3_extra": 0, "r3_perfect": 0,
            "r3_fail": 0}
    misses = []
    t0 = time.time()
    for r in recs:
        s1 = route_regex(r["sql"])
        s2, e2 = route_sqlglot(r["sql"])
        s3, e3 = route_ir(r["ir"]) if r["ir"] else (set(), "no-ir")
        if e2:
            stat["r2_fail"] += 1
        if e3 and e3 != "no-ir":
            stat["r3_fail"] += 1
        ref = s2 | s3
        if not ref:
            continue
        stat["n"] += 1
        stat["ref"] += len(ref)
        for tag, s, err in (("r1", s1, None), ("r2", s2, e2), ("r3", s3, e3)):
            if err == "no-ir":
                continue
            stat[tag + "_hit"] += len(s & ref)
            stat[tag + "_miss"] += len(ref - s)
            stat[tag + "_extra"] += len(s - ref)
            stat[tag + "_perfect"] += int(s == ref)
        if (ref - s1) and len(misses) < args.show:
            misses.append((sorted(ref - s1), r["sql"][:160]))
    dt = time.time() - t0

    print()
    print("=" * 74)
    print("table-reference recovery   (reference = sqlglot UNION ir)")
    print("=" * 74)
    print("scored queries: %d   reference table refs: %d   (%.1fs)"
          % (stat["n"], stat["ref"], dt))
    print()
    print("%-16s %10s %10s %10s %12s" %
          ("route", "recall", "missed", "spurious", "exact-match"))
    print("-" * 74)
    names = {"r1": "R1 regex", "r2": "R2 sqlglot", "r3": "R3 IR walk"}
    for tag in ("r1", "r2", "r3"):
        ref = stat["ref"] or 1
        n = stat["n"] or 1
        print("%-16s %9.2f%% %10d %10d %11.2f%%" % (
            names[tag], stat[tag + "_hit"] / ref * 100,
            stat[tag + "_miss"], stat[tag + "_extra"],
            stat[tag + "_perfect"] / n * 100))
    print()
    print("parse/transform failures:  R2 sqlglot %d   R3 IR %d"
          % (stat["r2_fail"], stat["r3_fail"]))

    if misses:
        print()
        print("=" * 74)
        print("examples the regex route misses")
        print("=" * 74)
        for miss, sql in misses:
            print("  missed %s" % miss)
            print("      %s" % " ".join(sql.split())[:150])

    # ---------------- dialect sensitivity of the SQL route ----------------
    if HAVE_SQLGLOT:
        print()
        print("=" * 74)
        print("R2 dialect sensitivity  (same SQL, different read= dialect)")
        print("=" * 74)
        dials = args.dialects.split(",")
        sample = [r for r in recs if r["sql"]][:4000]
        base = {}
        for d in dials:
            fail = 0
            diff = 0
            for r in sample:
                s, e = route_sqlglot(r["sql"], dialect=d)
                if e:
                    fail += 1
                    continue
                key = id(r)
                if d == dials[0]:
                    base[key] = s
                elif key in base and base[key] != s:
                    diff += 1
            print("  %-10s parse-fail %5d / %d    differs-from-%s %5d"
                  % (d, fail, len(sample), dials[0], diff))
        print("  NOTE: a policy engine on the SQL route needs one parser "
              "configuration per dialect; the IR route has none.")


if __name__ == "__main__":
    main()
