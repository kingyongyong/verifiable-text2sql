"""标准执行准确率（EX）重算：对静态检查判错的样本补做执行比对。

eval_harness.py --static-check 把 GROUP BY 覆盖不全的预测直接判错（static_invalid），
列存在性检查失败的预测也不再执行。SQLite 允许非聚合列不出现在 GROUP BY 中，Spider 的
gold 自身就有不少这种写法，因此该口径会把与 gold 写法相同、执行结果正确的预测判错。
本脚本读逐条报告，对这些样本直接执行预测 SQL 并与 gold 比对（多重集；gold 含 ORDER BY
时比较行序，同 eval_harness），输出新报告：category 改为执行判定的结果，原类别存入
static_category。其余样本原样保留。

用法: python exec_only.py --db-root DIR --out-dir OUT report_X.detail.json ...
"""
import argparse
import json
import re
import sqlite3
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

STATIC = {"static_invalid", "col_not_exist", "col_wrong_table"}


def fetch(conn, sql, timeout):
    t = threading.Timer(timeout, conn.interrupt)
    t.start()
    try:
        return [tuple(r) for r in conn.execute(sql).fetchmany(50000)]
    finally:
        t.cancel()


def judge(db, gold, pred, timeout):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="ignore")
    try:
        try:                              # 先跑预测：报错的不必再执行 gold
            p = fetch(conn, pred, timeout)
        except Exception as e:
            return "exec_error", str(e)[:80]
        try:
            g = fetch(conn, gold, timeout)
        except Exception as e:            # 与 eval_harness 一致：gold 失败不计分
            return "gold_broken", str(e)[:80]
    finally:
        conn.close()
    if Counter(g) != Counter(p):
        return "result_mismatch", ""
    if re.search(r"order\s+by", gold, re.I) and g != p:
        return "order_mismatch", ""
    return "ok", ""


def _work(job):
    return judge(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in a.reports:
        rows = json.loads(Path(f).read_text(encoding="utf-8"))
        moved = Counter()
        todo = [r for r in rows if r["category"] in STATIC and r.get("pred_sql")]
        jobs = [(str(Path(a.db_root) / r["db_id"] / f"{r['db_id']}.sqlite"),
                 r["gold_sql"], r["pred_sql"], a.timeout) for r in todo]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_work, jobs, chunksize=2))
        for r, (cat, why) in zip(todo, res):
            r["static_category"] = r["category"]
            moved[(r["category"], cat)] += 1
            # 执行报错的保留原类别（列名幻觉/列归属错误），便于结构指标统计
            if cat != "exec_error" or r["category"] == "static_invalid":
                r["category"], r["detail"] = cat, why
        n = sum(r["category"] == "ok" for r in rows)
        (out / Path(f).name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print(f"{Path(f).name:<44} EX {n}/{len(rows)}  "
              + "  ".join(f"{x}->{y}:{c}" for (x, y), c in sorted(moved.items())), flush=True)


if __name__ == "__main__":
    main()
