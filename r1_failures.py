"""论文 6.2 节：把 R1（正则改写）在嵌套层上的失败样本逐一归因。

用法：PYTHONIOENCODING=utf-8 python r1_failures.py .
读取 BIRD 与 Spider 的开发集及其数据库（目录依次取环境变量 DATA、data/、../data）与
policies_{bird,spider}_dev.json，复用 govern_bench_rw.py 的策略物化、改写与判定函数，只读打开原库；各类别的总数与 gb_{bird,spider}_dev2.json 的 nest 一致。

归因只看两点：R1 是否改动了查询，以及目标表在顶层 FROM/JOIN 中是否可见、共出现几次。
行级过滤在两个数据集嵌套层上的 72 个失败样本（BIRD 41，Spider 31）归为 3 种机制：
  原样放行（目标表只在内层出现）      泄漏 36
  只改写一处（目标表出现多次）        泄漏 17，过度限制 8
  集合运算中谓词插入错误的分支        执行报错 11
"""
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(CODE))
import govern_bench_rw as G                                  # noqa: E402
from sql_to_ir import schema_from_tables                     # noqa: E402

DATA = (Path(os.environ["DATA"]) if os.environ.get("DATA")
        else next((p for p in (CODE / "data", CODE.parent / "data") if p.is_dir()), CODE.parent / "data"))
SETS = [
    ("Spider", DATA / "spider/dev.json", DATA / "spider/tables.json",
     DATA / "spider/database", CODE / "policies_spider_dev.json"),
    ("BIRD", DATA / "bird/dev.json", DATA / "bird/dev_tables.json",
     DATA / "bird/dev_databases", CODE / "policies_bird_dev.json"),
]
TIMEOUT, CAP = 60.0, 20000


def mechanism(sql, out, table, verdict):
    toks = G.tokenize(sql)
    _, top, occ, _ = G.r1_scan(toks)
    if out == sql:
        return "原样放行" if table not in top else "未定位到目标"
    if verdict == "ERROR" and G.SETOP_RE.search(sql):
        return "集合运算中插入错误的分支"
    return "只改写一处" if occ.get(table, 0) > 1 else "误改或改名"


def main():
    total = Counter()
    for name, data, tables, root, policies in SETS:
        tabs = {t["db_id"]: t for t in json.loads(tables.read_text(encoding="utf-8"))}
        pols = json.loads(policies.read_text(encoding="utf-8"))["policies"]
        by_db = defaultdict(list)
        for r in G.load_data(data):
            by_db[r["db_id"]].append(r)
        count, mech = Counter(), Counter()
        for db, rows in by_db.items():
            if db not in pols:
                continue
            orig, low = G.schema_original(tabs[db]), schema_from_tables(tabs[db])
            path = G.db_file(root, db)
            plain = sqlite3.connect("file:%s?mode=ro" % str(path).replace("\\", "/"), uri=True)
            plain.text_factory = lambda b: b.decode("utf-8", "replace")
            plain.create_function("MASK", 1, G.mask_udf)
            ref = G.RefDB(path, orig)
            for kind in G.REWRITE_KINDS:
                pol = pols[db].get(kind)
                if not pol:
                    continue
                ref.build(kind, pol)
                for r in rows:
                    if not G.is_nested(r["sql"], pol.get("table")):
                        continue
                    base = G.run_sql(plain, r["sql"], TIMEOUT, CAP)
                    want = G.run_sql(ref.conn, r["sql"], TIMEOUT, CAP)
                    if not base["ok"] or not want["ok"] or base["capped"] or want["capped"]:
                        continue
                    if G.classify(want, base) == "OK":
                        continue                              # 策略不影响结果：不是有效样本对
                    out = G.route_r1(r["sql"], kind, pol, low)["sql"]
                    v = G.classify(want, G.run_sql(plain, out, TIMEOUT, CAP))
                    count[kind, v] += 1
                    if v != "OK":
                        key = (kind, mechanism(r["sql"], out, pol["table"].lower(), v), v)
                        mech[key] += 1
                        total[key] += 1
            ref.close()
            plain.close()
        print(f"== {name} 嵌套层：", dict(count))
        for k, n in sorted(mech.items()):
            print("   ", *k, n)
    print("== 合计")
    for k, n in sorted(total.items()):
        print("   ", *k, n)


if __name__ == "__main__":
    main()
