"""
A/B/C/D 实验的 SFT 数据构造 (build_sft_data.py)
=================================================

目标: 从同一份来源生成**配对**的训练数据，保证四组实验的唯一变量是输出目标。

  A/B 组 → target = gold SQL
  C/D 组 → target = gold IR JSON

同一条样本在两个文件里的 prompt 逐字节相同、样本顺序相同、划分相同。
这是单变量对照成立的前提；若两组各自独立构造，实验就废了。

输入:
  cov_*.json      —— coverage_report.py 的输出（含 question / sql / ir / class）
  tables.json     —— BIRD/Spider 的 schema 文件（dev_tables.json / train_tables.json / tables.json）

输出:
  out/sql_train.jsonl  out/sql_devin.jsonl  out/sql_devood.jsonl
  out/ir_train.jsonl   out/ir_devin.jsonl   out/ir_devood.jsonl
  out/stats.json       —— token 数对比、划分统计

样本过滤（默认全开，用 --no-filter 关闭）:
  · class != FULL 的丢弃（含 raw / 转换失败）
  · 执行不等价的丢弃（gold 或转换有问题）
  · gold 在 SQLite 上报错的丢弃（BIRD train 有 350 条 MySQL 语法）
  · 非规范形的丢弃（同义多形会污染生成目标）

用法:
  python build_sft_data.py \
      --cov cov_bird_train.json --tables bird/train/train_tables.json \
      --cov cov_spider_train.json --tables spider/tables.json \
      --ood-ratio 0.25 --out out/
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ir_serialize import dumps as ir_dumps, MODES as IR_MODES

try:
    from ir_lint import lint_ir
except ImportError:                       # 允许在没有 ir_lint 时降级运行
    def lint_ir(ir, allow_raw=False):
        return []


# ---------------------------------------------------------------- Schema 序列化
def _q(ident):
    """标识符若含空格/特殊字符/数字开头，加反引号。

    这不是可选的美化。BIRD 的 california_schools 等库有大量这类列名:
        Academic Year / Charter School (Y/N) / Percent (%) Eligible Free (K-12)
        2013-14 CALPADS Fall 1 Certification Status
    不加引号时 `Academic Year TEXT` 存在分隔符歧义 —— 模型无法判断列名到哪结束。
    而且 gold SQL 本身就写作 `Free Meal Count (K-12)`，schema 里展示反引号
    也是在示范正确的引用方式。
    """
    if ident and (ident.replace("_", "").isalnum() and not ident[0].isdigit()
                  and ident.isascii()):
        return ident
    return f"`{ident}`"


def load_tables(paths):
    """读入 BIRD/Spider 的 tables.json，返回 {db_id: schema_dict}"""
    out = {}
    for p in paths:
        for db in json.loads(Path(p).read_text(encoding="utf-8")):
            out[db["db_id"]] = db
    return out


def _flatten_keys(keys):
    """primary_keys 里复合主键是嵌套列表,如 [1, [3, 4], 7]。
    直接 set() 会因内层 list 不可哈希而崩溃。"""
    out = set()
    for k in keys or []:
        if isinstance(k, (list, tuple)):
            out.update(x for x in k if isinstance(x, int))
        elif isinstance(k, int):
            out.add(k)
    return out


def serialize_schema(db, max_cols_per_table=None):
    """把 tables.json 的 schema 压成紧凑文本。

    格式对四组实验完全一致，是受控变量之一，改动需同步重跑全部四组。

        tablename(col1 TYPE, `col with space` TYPE PK, ...)
        FK: t1.c1 -> t2.c2; ...
    """
    tnames = db["table_names_original"]
    cnames = db["column_names_original"]
    ctypes = db.get("column_types", ["" for _ in cnames])
    pks = _flatten_keys(db.get("primary_keys"))

    by_table = defaultdict(list)
    for idx, (tid, col) in enumerate(cnames):
        if tid < 0:                       # index 0 是 "*"
            continue
        typ = (ctypes[idx] or "").upper() if idx < len(ctypes) else ""
        mark = " PK" if idx in pks else ""
        by_table[tid].append(f"{_q(col)} {typ}{mark}".strip())

    lines = []
    for tid, tname in enumerate(tnames):
        cols = by_table.get(tid, [])
        if max_cols_per_table and len(cols) > max_cols_per_table:
            cols = cols[:max_cols_per_table] + [f"...(+{len(cols)-max_cols_per_table})"]
        lines.append(f"{_q(tname)}({', '.join(cols)})")

    fks = []
    for pair in db.get("foreign_keys", []) or []:
        try:
            a, b = pair
            if not (isinstance(a, int) and isinstance(b, int)):
                continue              # 个别数据集有复合外键，跳过
            ta, ca = cnames[a]
            tb, cb = cnames[b]
            if ta < 0 or tb < 0:
                continue
            fks.append(f"{_q(tnames[ta])}.{_q(ca)} -> {_q(tnames[tb])}.{_q(cb)}")
        except (IndexError, TypeError, ValueError):
            continue
    if fks:
        lines.append("FK: " + "; ".join(fks))
    return "\n".join(lines)


# ---------------------------------------------------------------- Prompt 模板
# 注意: 方言必须显式声明。不说明时模型会混用 T-SQL 的 [col] / MySQL 的 `col`，
# 生成的 SQL 在 SQLite 上直接报错 —— 那测出来的是"猜方言"的能力，不是
# text2sql 能力，基线不公平。BIRD 官方 prompt 与多数论文均显式声明 SQLite。
#
# 受控变量: 除 {fmt} 一词外，SQL 组与 IR 组的 prompt 逐字节相同。
PROMPT = """你是数据库专家，数据库为 SQLite。

数据库 schema:
{schema}

{evidence}问题: {question}

只输出{fmt}，不要解释。"""


def build_prompt(schema_text, question, evidence, fmt):
    ev = f"外部知识: {evidence}\n\n" if evidence else ""
    return PROMPT.format(schema=schema_text, evidence=ev, question=question, fmt=fmt)


# ---------------------------------------------------------------- 过滤
def keep(rec, no_filter=False):
    """返回 (是否保留, 丢弃原因)"""
    if no_filter:
        return True, ""
    if not rec.get("ir"):
        return False, "无IR"
    if rec.get("class") != "FULL":
        return False, f"class={rec.get('class')}"
    if rec.get("exec_match") is False:
        return False, "执行不等价"
    if rec.get("exec_ordered") is False:
        return False, "行序不等价"
    note = rec.get("exec_note") or ""
    if note.startswith("gold_error"):
        return False, "gold在SQLite上报错"
    if lint_ir(rec["ir"]):
        return False, "非规范形"
    return True, ""


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", action="append", required=True,
                    help="coverage_report 输出，可重复")
    ap.add_argument("--tables", action="append", required=True,
                    help="tables.json，可重复；与 --cov 顺序无关，按 db_id 匹配")
    ap.add_argument("--raw-data", action="append", default=[],
                    help="原始数据集 json(含 evidence 字段)，可重复；BIRD 需要")
    ap.add_argument("--out", default="out")
    ap.add_argument("--ood-ratio", type=float, default=0.25,
                    help="按 db_id 划出多少比例的库做域外验证集")
    ap.add_argument("--devin-ratio", type=float, default=0.05,
                    help="从域内再切多少比例做域内验证集")
    ap.add_argument("--ir-mode", choices=IR_MODES, default="compact",
                    help="IR 序列化档位。compact=去空格(默认，无脑选择)；"
                         "short=短键，再省约 36%% token，但偏离预训练分布，"
                         "需作为消融验证；verbose=带空格基线。"
                         "注意：这是受控变量，换档必须重新训练")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    schemas = load_tables(args.tables)
    print(f"载入 schema: {len(schemas)} 个库")

    # evidence 只在原始数据集里，coverage_report 没带出来
    evidence = {}
    for p in args.raw_data:
        for i, row in enumerate(json.loads(Path(p).read_text(encoding="utf-8"))):
            key = (row.get("db_id", ""), row.get("question", ""))
            if row.get("evidence"):
                evidence[key] = row["evidence"]
    if args.raw_data:
        print(f"载入 evidence: {len(evidence)} 条")

    # ---- 收集样本 ----
    samples, dropped = [], Counter()
    for f in args.cov:
        for rec in json.loads(Path(f).read_text(encoding="utf-8")):
            ok, why = keep(rec, args.no_filter)
            if not ok:
                dropped[why] += 1
                continue
            db_id = rec.get("db_id", "")
            if db_id not in schemas:
                dropped[f"schema缺失:{db_id}"] += 1
                continue
            q = rec.get("question", "")
            samples.append({
                "db_id": db_id,
                "question": q,
                "evidence": evidence.get((db_id, q), ""),
                "sql": " ".join(rec["sql"].split()),
                "ir": rec["ir"],
                "src": Path(f).stem,
            })

    print(f"\n可用样本: {len(samples)}")
    if dropped:
        print("丢弃统计:")
        for k, v in dropped.most_common(12):
            print(f"  {k:<28} {v}")

    # ---- 按 db_id 划分 OOD（schema 零重叠）----
    dbs = sorted({s["db_id"] for s in samples})
    random.shuffle(dbs)
    n_ood = max(1, int(len(dbs) * args.ood_ratio))
    ood_dbs = set(dbs[:n_ood])
    print(f"\n划分: 共 {len(dbs)} 个库 → 域外 {len(ood_dbs)} 个 / 域内 {len(dbs)-len(ood_dbs)} 个")

    indomain = [s for s in samples if s["db_id"] not in ood_dbs]
    ood = [s for s in samples if s["db_id"] in ood_dbs]
    random.shuffle(indomain)
    n_devin = int(len(indomain) * args.devin_ratio)
    devin, train = indomain[:n_devin], indomain[n_devin:]
    print(f"  train {len(train)} | dev-in {len(devin)} | dev-ood {len(ood)}")

    # ---- 写出（两套文件逐条对齐）----
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tok_sql, tok_ir = [], []

    for name, part in [("train", train), ("devin", devin), ("devood", ood)]:
        suffix = "" if args.ir_mode == "compact" else f"_{args.ir_mode}"
        fs = (outdir / f"sql_{name}.jsonl").open("w", encoding="utf-8")
        fi = (outdir / f"ir_{name}{suffix}.jsonl").open("w", encoding="utf-8")
        for s in part:
            schema_text = serialize_schema(schemas[s["db_id"]])
            p_sql = build_prompt(schema_text, s["question"], s["evidence"], " SQL")
            p_ir = build_prompt(schema_text, s["question"], s["evidence"], " JSON-IR")
            ir_txt = ir_dumps(s["ir"], mode=args.ir_mode)
            meta = {"db_id": s["db_id"], "src": s["src"], "question": s["question"]}
            fs.write(json.dumps({"prompt": p_sql, "completion": s["sql"], **meta},
                                ensure_ascii=False) + "\n")
            fi.write(json.dumps({"prompt": p_ir, "completion": ir_txt, **meta},
                                ensure_ascii=False) + "\n")
            tok_sql.append(len(s["sql"]) / 3.5)      # 粗估 token：字符数/3.5
            tok_ir.append(len(ir_txt) / 3.5)
        fs.close()
        fi.close()
        print(f"  写出 {name}: {len(part)} 条")

    # ---- token 开销对比（论文里必须报的数）----
    def pct(a, p):
        a = sorted(a)
        return a[min(int(len(a) * p), len(a) - 1)] if a else 0

    stats = {
        "ir_mode": args.ir_mode,
        "n_train": len(train), "n_devin": len(devin), "n_devood": len(ood),
        "n_dbs_total": len(dbs), "n_dbs_ood": len(ood_dbs),
        "ood_dbs": sorted(ood_dbs),
        "sql_tokens": {"median": pct(tok_sql, .5), "p90": pct(tok_sql, .9)},
        "ir_tokens": {"median": pct(tok_ir, .5), "p90": pct(tok_ir, .9)},
        "ir_over_sql": (pct(tok_ir, .5) / pct(tok_sql, .5)) if tok_sql else 0,
        "dropped": dict(dropped),
    }
    (outdir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n目标序列长度(粗估 token):")
    print(f"  SQL  中位数 {stats['sql_tokens']['median']:6.0f}  p90 {stats['sql_tokens']['p90']:6.0f}")
    print(f"  IR   中位数 {stats['ir_tokens']['median']:6.0f}  p90 {stats['ir_tokens']['p90']:6.0f}")
    print(f"  IR/SQL 倍数 {stats['ir_over_sql']:.2f}x   ← 论文必报，也是序列化消融的起点")
    print(f"\n输出目录: {outdir}/")


if __name__ == "__main__":
    main()
