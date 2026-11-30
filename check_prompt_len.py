"""
Prompt 长度体检 (check_prompt_len.py)
======================================

回答三个问题:
  1. 最长的 schema 有多长? 会不会超上下文被截断?
  2. 训练时 cutoff_len 该设多少?(规则: p99 向上取整到 256 的倍数)
  3. IR 目标比 SQL 目标长多少倍?(论文成本表的第一个数)

用法:
  # 只看 prompt（推理前用）
  python check_prompt_len.py --model $MODEL \\
      --data $DATA/bird/dev.json --tables $DATA/bird/dev_tables.json

  # 看完整训练样本（build_sft_data 之后用）
  python check_prompt_len.py --model $MODEL --sft sft_data/sql_train.jsonl sft_data/ir_train.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_sft_data import serialize_schema, build_prompt, load_tables  # noqa: E402


def stat(name, lens):
    if not lens:
        return None
    lens = sorted(lens)
    n = len(lens)
    g = lambda p: lens[min(int(n * p), n - 1)]
    print(f"  {name:<22} 中位 {g(.5):>6}  p90 {g(.9):>6}  "
          f"p99 {g(.99):>6}  max {lens[-1]:>6}")
    return {"median": g(.5), "p90": g(.9), "p99": g(.99), "max": lens[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="用它的 tokenizer")
    ap.add_argument("--data", help="dev.json（体检 prompt）")
    ap.add_argument("--tables", action="append", default=[])
    ap.add_argument("--sft", nargs="*", default=[], help="sft jsonl（体检完整样本）")
    ap.add_argument("--ctx", type=int, default=8192, help="模型上下文上限")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    bar = "=" * 68

    # ---------- 模式 1: 体检 prompt ----------
    if args.data:
        tables = load_tables(args.tables)
        rows = json.loads(Path(args.data).read_text(encoding="utf-8"))

        print(f"\n{bar}\nSchema 长度（按库）\n{bar}")
        sch_len = {}
        for db_id, db in tables.items():
            txt = serialize_schema(db)
            sch_len[db_id] = len(tok(txt)["input_ids"])
        for db_id, L in sorted(sch_len.items(), key=lambda x: -x[1]):
            n_tab = len(tables[db_id]["table_names_original"])
            n_col = len(tables[db_id]["column_names_original"]) - 1
            flag = "  ← ⚠ 过长" if L > args.ctx * 0.6 else ""
            print(f"  {db_id:<28}{L:>7} tok  ({n_tab} 表 {n_col} 列){flag}")

        print(f"\n{bar}\n完整 prompt 长度\n{bar}")
        lens, over = [], []
        for r in rows:
            db_id = r.get("db_id", "")
            if db_id not in tables:
                continue
            p = build_prompt(serialize_schema(tables[db_id]),
                             r.get("question", ""), r.get("evidence", "") or "",
                             " SQL")
            L = len(tok(p)["input_ids"])
            lens.append(L)
            if L > args.ctx - 512:          # 留 512 给生成
                over.append((db_id, L))
        s = stat("prompt", lens)
        if over:
            print(f"\n  ⚠ {len(over)} 条 prompt 超出 (ctx {args.ctx} - 512 生成余量)")
            for db_id, L in sorted(set(over), key=lambda x: -x[1])[:5]:
                print(f"      {db_id}: {L} tok")
            print("  → 需要 schema 裁剪，或把 --max-len 调大")
        else:
            print(f"\n  ✓ 全部 prompt 在 {args.ctx} 上下文内（含 512 生成余量）")

        # gold 长度，估计 max_new_tokens
        gl = [len(tok(r.get("SQL") or r.get("query") or "")["input_ids"])
              for r in rows if (r.get("SQL") or r.get("query"))]
        print(f"\n{bar}\ngold SQL 长度（定 --max-new）\n{bar}")
        gs = stat("gold SQL", gl)
        if gs:
            print(f"\n  → 建议 --max-new = {max(256, ((gs['max'] * 2) // 128 + 1) * 128)}"
                  f"  (max 的 2 倍，留出模型啰嗦的余量)")

    # ---------- 模式 2: 体检训练样本 ----------
    if args.sft:
        print(f"\n{bar}\n训练样本长度（定 cutoff_len）\n{bar}")
        res = {}
        for f in args.sft:
            lens, comp = [], []
            for line in Path(f).open(encoding="utf-8"):
                d = json.loads(line)
                pl = len(tok(d["prompt"])["input_ids"])
                cl = len(tok(d["completion"])["input_ids"])
                lens.append(pl + cl)
                comp.append(cl)
            name = Path(f).stem
            print(f"\n{name}:")
            full = stat("prompt+completion", lens)
            tgt = stat("completion(目标)", comp)
            res[name] = {"full": full, "target": tgt}
            if full:
                cut = ((full["p99"] // 256) + 1) * 256
                print(f"  → cutoff_len 建议 = {cut}  (p99={full['p99']} 上取整到 256 倍数)")

        # IR / SQL 倍数
        sqlk = next((k for k in res if "sql" in k.lower()), None)
        irk = next((k for k in res if k != sqlk), None)
        if sqlk and irk and res[sqlk]["target"] and res[irk]["target"]:
            a = res[sqlk]["target"]["median"]
            b = res[irk]["target"]["median"]
            print(f"\n{bar}")
            print(f"★ 目标序列 IR/SQL 倍数 = {b}/{a} = {b/a:.2f}x")
            print("  这是论文成本表的第一个数字，也是序列化压缩的起点")
            print(bar)
        # 两个文件必须条数一致（配对数据的前提）
        counts = {Path(f).stem: sum(1 for _ in Path(f).open(encoding='utf-8'))
                  for f in args.sft}
        if len(set(counts.values())) > 1:
            print(f"\n  ⚠⚠ 两个文件条数不一致 {counts} —— 配对被破坏，单变量对照失效！")


if __name__ == "__main__":
    main()
