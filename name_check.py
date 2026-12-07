"""
名字解析回验 (name_check.py)
==============================

为什么需要它
------------
coverage_report.py 的五级验证里，能发现“列归属错误”的只有执行等价一级：

  - 语法回验用 sqlglot 解析，比 SQLite 宽松。例如列限定符 `transaction.X`
    sqlglot 能解析，SQLite 却报语法错误（TRANSACTION 是 SQLite 保留字）。
  - AST 往返判据为了容纳 [L4] 补出的表名，规则⑩剥掉了全部列限定符与表别名，
    因此把列归到错误的表、甚至归到越出作用域的别名，AST 仍判为一致。

BIRD train 没有随附数据库文件，执行等价无法进行，上述两类错误在该数据集上
原本完全没有被检验。

本脚本用与第 6.1 节拒绝型判据相同的办法补上这一环：按 tables.json 建一个
只有表结构、没有数据的内存库，对 gold SQL 与编译输出分别做 SQLite 预编译
（EXPLAIN）。SQLite 在预编译阶段完成全部名字解析，因此“引用了不存在的列/
越出作用域的别名、标识符缺引号”都会在这里报错，而不需要真实数据。

判定：gold 能预编译而编译输出不能 → 转换或编译引入了错误。
gold 自身不能预编译的样本（tables.json 与实际库不一致、gold 本身有误）无法据此
判定，单独计数。

用法:
  python name_check.py cov_*_l4.json --tables bird/dev_tables.json \\
      --tables bird/train_tables.json --tables spider/tables.json
"""
import argparse
import glob
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_empty_db(db: dict) -> sqlite3.Connection:
    """按 tables.json 的一项建只有表结构的内存库。"""
    con = sqlite3.connect(":memory:")
    cols = defaultdict(list)
    for ti, cname in db["column_names_original"]:
        if ti >= 0:
            cols[ti].append(cname)
    for ti, tname in enumerate(db["table_names_original"]):
        if tname.lower().startswith("sqlite_"):      # SQLite 内部表名，不能建
            continue
        body = ", ".join(_q(c) for c in cols[ti]) or "_dummy"
        con.execute(f"CREATE TABLE {_q(tname)} ({body})")
    return con


def prepare_error(con: sqlite3.Connection, sql: str):
    """预编译 sql，成功返回 None，失败返回错误信息。"""
    try:
        con.execute("EXPLAIN " + sql)
        return None
    except Exception as e:  # noqa: BLE001
        return str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="coverage_report.json（含 sql 与 gen_sql 字段）")
    ap.add_argument("--tables", action="append", required=True,
                    help="tables.json，可重复")
    ap.add_argument("--out", help="把编译输出预编译失败的样本写入此 json")
    args = ap.parse_args()

    schemas = {}
    for tp in args.tables:
        for db in json.loads(Path(tp).read_text(encoding="utf-8")):
            schemas[db["db_id"]] = db

    files = []
    for f in args.files:                 # Windows shell 不展开通配符
        files.extend(sorted(glob.glob(f)) or [f])

    failures = []
    grand = Counter()
    print(f"{'文件':<28}{'条数':>7}{'gold 可预编译':>14}{'其中输出可预编译':>18}"
          f"{'输出失败':>9}{'gold 不可预编译':>16}")
    for f in files:
        conns = {}
        c = Counter()
        for rec in json.loads(Path(f).read_text(encoding="utf-8")):
            c["n"] += 1
            gen = rec.get("gen_sql")
            db = schemas.get(rec.get("db_id"))
            if not gen or db is None:
                c["skip"] += 1
                continue
            con = conns.get(rec["db_id"])
            if con is None:
                con = conns[rec["db_id"]] = build_empty_db(db)
            eg = prepare_error(con, rec["sql"])
            if eg is not None:
                c["gold_fail"] += 1
                continue
            c["gold_ok"] += 1
            ec = prepare_error(con, gen)
            if ec is None:
                c["gen_ok"] += 1
            else:
                c["gen_fail"] += 1
                failures.append({"file": f, "id": rec.get("id"),
                                 "db_id": rec.get("db_id"), "error": ec,
                                 "sql": rec["sql"], "gen_sql": gen})
        grand.update(c)
        print(f"{Path(f).name:<28}{c['n']:>7}{c['gold_ok']:>14}{c['gen_ok']:>18}"
              f"{c['gen_fail']:>9}{c['gold_fail']:>16}")
    print(f"{'合计':<28}{grand['n']:>7}{grand['gold_ok']:>14}{grand['gen_ok']:>18}"
          f"{grand['gen_fail']:>9}{grand['gold_fail']:>16}")
    if grand["skip"]:
        print(f"（另有 {grand['skip']} 条无编译输出或无 schema，未检查）")

    for x in failures[:20]:
        print(f"\n[{Path(x['file']).name} #{x['id']}] {x['error']}")
        print("  GOLD:", " ".join(x["sql"].split())[:300])
        print("  GEN :", " ".join(x["gen_sql"].split())[:300])
    if args.out:
        Path(args.out).write_text(json.dumps(failures, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(f"\n失败明细已写入 {args.out}")


if __name__ == "__main__":
    main()
