import json, os
from collections import Counter, defaultdict
from pathlib import Path

O = os.environ["OUT"]
b  = json.load(open(O + "/report_b.detail.json"))
d  = json.load(open(O + "/report_d_l4v3.detail.json"))
bar = "=" * 72

pairs = [(x, y) for x, y in zip(b, d)
         if x["category"] != "gold_broken" and y["category"] != "gold_broken"]
B_only = [(x, y) for x, y in pairs if x["category"] == "ok" and y["category"] != "ok"]
D_only = [(x, y) for x, y in pairs if x["category"] != "ok" and y["category"] == "ok"]
both   = [(x, y) for x, y in pairs if x["category"] == "ok" and y["category"] == "ok"]
neither= [(x, y) for x, y in pairs if x["category"] != "ok" and y["category"] != "ok"]

print(bar); print("[1] 2x2 contingency"); print(bar)
print("  both ok      : %4d" % len(both))
print("  B only ok    : %4d   <- D failed here" % len(B_only))
print("  D only ok    : %4d   <- B failed here" % len(D_only))
print("  neither      : %4d" % len(neither))
print("  oracle union : %4d / %d = %.2f%%" %
      (len(both) + len(B_only) + len(D_only), len(pairs),
       (len(both) + len(B_only) + len(D_only)) / len(pairs) * 100))

print(bar); print("[2] why the loser failed"); print(bar)
print("  on B-only-ok rows, D's error category:")
for k, v in Counter(y["category"] for _, y in B_only).most_common():
    print("     %-20s %4d  (%.1f%%)" % (k, v, v / len(B_only) * 100))
print("  on D-only-ok rows, B's error category:")
for k, v in Counter(x["category"] for x, _ in D_only).most_common():
    print("     %-20s %4d  (%.1f%%)" % (k, v, v / len(D_only) * 100))

print(bar); print("[3] discordance by difficulty / db"); print(bar)
for name, grp in [("B only", B_only), ("D only", D_only)]:
    print("  %-8s difficulty:" % name,
          dict(Counter(x["difficulty"] for x, _ in grp).most_common()))
net = Counter()
for x, _ in B_only: net[x["db_id"]] -= 1
for x, _ in D_only: net[x["db_id"]] += 1
print("  net (D-B) by db_id, sorted:")
for k, v in sorted(net.items(), key=lambda z: z[1]):
    print("     %-28s %+d" % (k, v))

print(bar); print("[4] gold shape of discordant rows"); print(bar)
def feat(sql):
    s = sql.upper()
    return ("JOIN" in s, "SELECT" in s[6:], "GROUP BY" in s, "ORDER BY" in s)
for name, grp in [("both ok", both), ("B only", B_only),
                  ("D only", D_only), ("neither", neither)]:
    n = len(grp)
    f = [feat(x["gold_sql"]) for x, _ in grp]
    print("  %-8s n=%4d | JOIN %5.1f%% | nested %5.1f%% | GROUPBY %5.1f%% | ORDERBY %5.1f%%" %
          (name, n,
           sum(1 for z in f if z[0]) / n * 100, sum(1 for z in f if z[1]) / n * 100,
           sum(1 for z in f if z[2]) / n * 100, sum(1 for z in f if z[3]) / n * 100))

print(bar); print("[5] 5 examples where D wins, B fails"); print(bar)
for x, y in D_only[:5]:
    print("  Q   :", x["question"][:88])
    print("  gold:", x["gold_sql"][:110])
    print("  B(%s): %s" % (x["category"], x.get("pred_sql", x["pred"])[:110]))
    print("  D   :", y.get("pred_sql", "")[:110]); print()
