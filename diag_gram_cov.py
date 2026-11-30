"""Diagnose which gold IRs a grammar tier rejects, and why.

Runs the JSON-schema validator that the constrained decoder is built from,
over a cov_*.json corpus, and buckets the failures by schema path so the
hole is identifiable rather than just counted.

  python diag_gram_cov.py --cov cov_spider_dev_l4.json \
      --gram $OUT/grammars_spider_l4 --tier l4
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator as V

TIERS = {"strict": "%s.schema.json",
         "l4": "%s.l4.schema.json",
         "loose": "%s.loose.schema.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", required=True)
    ap.add_argument("--gram", required=True)
    ap.add_argument("--tier", default="l4", choices=list(TIERS))
    ap.add_argument("--show", type=int, default=6)
    ap.add_argument("--dump", default="", help="write failing records to this jsonl")
    args = ap.parse_args()

    gram = Path(args.gram)
    recs = json.loads(Path(args.cov).read_text(encoding="utf-8"))
    recs = [r for r in recs if r.get("ir")]
    print("corpus %s: %d records with IR" % (args.cov, len(recs)))
    print("grammar dir %s, tier %s" % (gram, args.tier))

    cache = {}

    def val(db):
        if db not in cache:
            f = gram / (TIERS[args.tier] % db)
            if not f.exists():
                cache[db] = None
            else:
                cache[db] = V(json.loads(f.read_text(encoding="utf-8")))
        return cache[db]

    npass = nfail = nogram = 0
    paths = Counter()
    kinds = Counter()
    per_db = Counter()
    examples = []
    failed = []

    for r in recs:
        db = r.get("db_id")
        v = val(db)
        if v is None:
            nogram += 1
            continue
        ir = {k: x for k, x in r["ir"].items() if not k.startswith("_")}
        errs = sorted(v.iter_errors(ir), key=lambda e: len(e.absolute_path))
        if not errs:
            npass += 1
            continue
        nfail += 1
        per_db[db] += 1
        e = errs[0]
        # generalise the instance path: drop list indices
        p = "/".join(str(x) for x in e.absolute_path if not isinstance(x, int))
        paths[p or "<root>"] += 1
        kinds[e.validator] += 1
        if len(examples) < args.show:
            examples.append((db, p, e.validator,
                             str(e.message)[:180],
                             (r.get("sql") or "")[:150]))
        failed.append(r)

    tot = npass + nfail
    print()
    print("=" * 74)
    print("pass %d / %d = %.2f%%   fail %d   no-grammar %d"
          % (npass, tot, npass / tot * 100 if tot else 0, nfail, nogram))
    print("=" * 74)
    if not nfail:
        return

    print("\nfailure location (instance path, list indices stripped)")
    for k, v2 in paths.most_common(15):
        print("  %-46s %5d  (%5.1f%%)" % (k, v2, v2 / nfail * 100))

    print("\nfailing validator keyword")
    for k, v2 in kinds.most_common(10):
        print("  %-46s %5d  (%5.1f%%)" % (k, v2, v2 / nfail * 100))

    print("\nmost affected databases")
    for k, v2 in per_db.most_common(10):
        print("  %-46s %5d" % (k, v2))

    print("\nexamples")
    for db, p, kind, msg, sql in examples:
        print("  [%s] %s / %s" % (db, p or "<root>", kind))
        print("      msg: %s" % msg)
        print("      sql: %s" % " ".join(sql.split()))

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            for r in failed:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("\nwrote %d failing records to %s" % (len(failed), args.dump))


if __name__ == "__main__":
    main()
