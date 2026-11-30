"""Positive/negative tests for govern.py. ASCII-only."""
import copy
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from govern import govern, PolicyViolation          # noqa: E402
from compiler import Compiler                     # noqa: E402


def C(ir):
    return Compiler(strict=True).compile_query(ir)


def col(t, c, occ=0):
    return {"expr": "column", "name": c, "table": t, "occ": occ}


def lit(v):
    return {"expr": "literal", "value": v}


def eq(l, r):
    return {"cond": "compare", "op": "=", "left": l, "right": r}


POLICY = {
    "table_allow": ["schools", "satscores", "frpm"],
    "row_filter": {"schools": eq(col("schools", "County"), lit("Alameda"))},
    "column_mask": {"schools": ["Phone"]},
    "column_deny": {"frpm": ["Free Meal Count (K-12)"]},
}

CASES = [
    ("POS1 top-level FROM", {
        "select": [col("schools", "CDSCode")],
        "from": {"source": "table", "name": "schools", "alias": "T1"}},
     "inject"),

    ("POS2 inside subquery", {
        "select": [col("satscores", "cds")],
        "from": {"source": "table", "name": "satscores", "alias": "T1"},
        "where": {"cond": "in", "expr": col("satscores", "cds"),
                  "subquery": {
                      "select": [col("schools", "CDSCode")],
                      "from": {"source": "table", "name": "schools",
                               "alias": "T2"}}}},
     "inject"),

    ("POS3 self-join 2 scopes", {
        "select": [col("schools", "CDSCode", 0)],
        "from": {"source": "join", "join_type": "inner",
                 "left": {"source": "table", "name": "schools", "alias": "T1"},
                 "right": {"source": "table", "name": "schools", "alias": "T2"},
                 "on": eq(col("schools", "CDSCode", 0),
                          col("schools", "CDSCode", 1))}},
     "inject"),

    ("POS4 inside CTE body", {
        "with": [{"name": "x", "query": {
            "select": [col("schools", "CDSCode")],
            "from": {"source": "table", "name": "schools", "alias": "T1"}}}],
        "select": [{"expr": "column", "name": "CDSCode", "table": "x"}],
        "from": {"source": "table", "name": "x"}},
     "inject"),

    ("POS5 masked column", {
        "select": [col("schools", "Phone")],
        "from": {"source": "table", "name": "schools", "alias": "T1"}},
     "mask"),

    ("NEG1 untouched table", {
        "select": [col("satscores", "cds")],
        "from": {"source": "table", "name": "satscores", "alias": "T1"}},
     "unchanged"),

    ("NEG2 table off allowlist", {
        "select": [col("students", "id")],
        "from": {"source": "table", "name": "students", "alias": "T1"}},
     "deny"),

    ("NEG3 denied column", {
        "select": [col("frpm", "Free Meal Count (K-12)")],
        "from": {"source": "table", "name": "frpm", "alias": "T1"}},
     "deny"),

    ("NEG4 bad table in subq", {
        "select": [col("schools", "CDSCode")],
        "from": {"source": "table", "name": "schools", "alias": "T1"},
        "where": {"cond": "in", "expr": col("schools", "CDSCode"),
                  "subquery": {
                      "select": [col("secret", "id")],
                      "from": {"source": "table", "name": "secret",
                               "alias": "T9"}}}},
     "deny"),

    ("NEG5 bad table in CTE", {
        "with": [{"name": "y", "query": {
            "select": [col("secret", "id")],
            "from": {"source": "table", "name": "secret", "alias": "T1"}}}],
        "select": [{"expr": "column", "name": "id", "table": "y"}],
        "from": {"source": "table", "name": "y"}},
     "deny"),
]


def run():
    npass = nfail = 0
    for name, ir, expect in CASES:
        orig = json.dumps(ir, sort_keys=True)
        try:
            out, st = govern(copy.deepcopy(ir), POLICY)
            sql = C(out)
            if st["masked"]:
                got = "mask"
            elif st["filtered_scopes"]:
                got = "inject"
            else:
                got = "unchanged"
            good = (expect == got)
            if expect == "unchanged":
                good = good and json.dumps(out, sort_keys=True) == orig
            print("%-24s expect=%-10s got=%-10s %s" % (
                name, expect,
                "%s(%d)" % (got, st["masked"] + st["filtered_scopes"]),
                "OK" if good else "FAIL"))
            print("     %s" % sql.replace("\n", " ")[:120])
        except PolicyViolation as e:
            good = (expect == "deny")
            print("%-24s expect=%-10s got=DENY       %s   [%s]" % (
                name, expect, "OK" if good else "FAIL", e))
        except Exception as e:  # noqa: BLE001
            good = False
            print("%-24s expect=%-10s got=ERROR      FAIL   %s: %s" % (
                name, expect, type(e).__name__, e))
        npass += bool(good)
        nfail += (not good)
    print("\n%d passed, %d failed" % (npass, nfail))
    return nfail


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
