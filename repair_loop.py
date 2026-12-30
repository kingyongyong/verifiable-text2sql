"""
自我修正回路 (repair_loop.py)
===============================

**为什么单独抽出来**

E 组(IR + L4 + 修复)要与带修复的 SQL 组对照。如果 IR 侧带修复而 SQL 侧不带，
提升就分不清是 IR 的功劳还是修复层的功劳 —— 审稿人一定会问
"SQL 也能用 sqlglot 解析后做同样的校验，为什么需要 IR"。

所以 B/G(SQL 侧)与 E(IR 侧)必须共用**同一套修复逻辑**:同样的诊断项、同样的轮数上限、
同样的反馈模板、同样的解码参数。本文件把骨架和钩子分开:

    骨架(共用)     : 诊断 → 若失败则把错误回灌 → 重新生成 → 再诊断
    钩子(按格式分派) : diagnose_sql / diagnose_ir
                      SQL 走 sqlglot AST，IR 走编译器 + ir_lint

文献支持:on-prem benchmark 报告自我修正在三个模型家族上都稳健有效
(CodeLlama-7B、Llama-3.1-8B 上 p < 1e-10)，只在最强模型上收益收窄。

诊断项(两种格式逐条对齐):

  | 检查            | SQL 侧                | IR 侧                    |
  |----------------|----------------------|--------------------------|
  | 可解析          | sqlglot.parse_one     | json.loads               |
  | 规范形          | —                     | ir_lint                  |
  | 可编译          | —                     | compile_json(strict)     |
  | 表/列存在       | check_schema_refs     | 同左(编译后的 SQL 上做)   |
  | GROUP BY 覆盖   | check_groupby_coverage| 同左                     |
  | 可执行          | sqlite3               | 同左                     |
  | 非空结果        | 行数 > 0              | 同左                     |

修复时的约束(--grammar-dir/--grammar-level)须与首轮一致:
  B = SQL 无约束；G = SQL + 按库 SQL 语法(level=sql)；E = IR + L4。

--sqlite-dq(v12):表/列存在性诊断按 SQLite 双引号回退语义处理，与
eval_harness.py --sqlite-dq 的评分口径一致。不加时 Spider 风格的
`= "France"` 会被误诊为"引用了不存在的列"(Spider 上每个种子 120～170 条
SQL 预测受影响，IR 侧为 0 条)，SQL 侧得到错误反馈，两侧诊断不再对等。

用法:
  python repair_loop.py --model $MODEL --lora $OUT/lora_sql --fmt sql \\
      --pred $OUT/preds_a.jsonl --db-root $DATA/bird/dev_databases \\
      --tables $DATA/bird/dev_tables.json --max-rounds 2 \\
      --out $OUT/preds_b.jsonl
"""
import argparse
import json
import sqlite3
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sqlglot                                                    # noqa: E402
from compiler import compile_json, SQLCompileError                # noqa: E402
import eval_harness                                               # noqa: E402
from eval_harness import (load_schemas, check_schema_refs,        # noqa: E402
                          check_groupby_coverage, _strip_fence)
try:
    from ir_lint import lint_ir
except ImportError:
    def lint_ir(ir, allow_raw=False):
        return []


# ============================================================ 诊断
class Diag:
    """一次诊断的结果。ok=True 表示无需修复。"""
    __slots__ = ("ok", "kind", "msg", "sql")

    def __init__(self, ok, kind="", msg="", sql=None):
        self.ok, self.kind, self.msg, self.sql = ok, kind, msg, sql


def _exec_check(db_path, sql, timeout_s=30.0):
    """执行一次，返回 (是否成功, 错误信息, 行数)。"""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        cur = conn.cursor()
    except Exception as e:
        return False, f"无法打开数据库: {e}", 0
    timer = threading.Timer(timeout_s, conn.interrupt)
    timer.start()
    try:
        rows = cur.execute(sql).fetchmany(5000)
        return True, "", len(rows)
    except Exception as e:
        return False, str(e)[:200], 0
    finally:
        timer.cancel()
        conn.close()


def _common_checks(sql, schema, db_path, check_empty):
    """SQL 与 IR 编译产物共用的后半段检查 —— 保证两侧完全对齐。"""
    ok, missing = check_schema_refs(sql, schema)
    if not ok:
        return Diag(False, "schema_halluc",
                    "引用了不存在的表或列: " + ", ".join(missing[:5]), sql)

    ok, miss_gb = check_groupby_coverage(sql)
    if not ok:
        return Diag(False, "groupby",
                    "SELECT 中的非聚合列必须出现在 GROUP BY 里，缺少: "
                    + ", ".join(miss_gb[:5]), sql)

    if db_path:
        ok, err, nrow = _exec_check(db_path, sql)
        if not ok:
            return Diag(False, "exec_error", f"执行报错: {err}", sql)
        if check_empty and nrow == 0:
            return Diag(False, "empty_result",
                        "执行成功但返回 0 行。通常是筛选值写错了"
                        "(大小写、拼写、或该值不在表中)，请检查 WHERE 条件。", sql)
    return Diag(True, sql=sql)


def diagnose_sql(text, schema, db_path, check_empty):
    sql = _strip_fence(text, "sql")
    if not sql:
        return Diag(False, "parse_error", "输出为空")
    if sql.count(";") >= 1:
        head = sql.split(";")[0].strip()
        if head.lower().startswith(("select", "with")):
            sql = head
    try:
        sqlglot.parse_one(sql, read="sqlite")
    except Exception as e:
        return Diag(False, "parse_error", f"SQL 语法错误: {str(e)[:150]}")
    return _common_checks(sql, schema, db_path, check_empty)


def diagnose_ir(text, schema, db_path, check_empty):
    txt = _strip_fence(text, "json")
    if not txt:
        return Diag(False, "parse_error", "输出为空")
    try:
        ir = json.loads(txt)
    except Exception as e:
        return Diag(False, "parse_error", f"不是合法 JSON: {str(e)[:150]}")

    iss = lint_ir(ir)
    if iss:
        return Diag(False, "noncanonical",
                    "IR 不是规范形: " + "; ".join(repr(i) for i in iss[:3]))
    try:
        sql = compile_json(ir, strict=True)
    except (SQLCompileError, Exception) as e:
        return Diag(False, "compile_error",
                    f"IR 无法编译成 SQL: {type(e).__name__}: {str(e)[:150]}")
    return _common_checks(sql, schema, db_path, check_empty)


DIAGNOSE = {"sql": diagnose_sql, "ir": diagnose_ir}


# ============================================================ 反馈模板
# 两种格式用同一个模板骨架，只有格式名不同 —— 又一个受控变量
FEEDBACK = """你刚才输出的{fmt}有问题:

{bad}

问题: {msg}

请修正后重新输出{fmt}，只输出{fmt}本身，不要解释。"""


def build_feedback(prompt, bad_output, diag, fmt):
    """把错误回灌成新的 prompt。保留原始 prompt(含 schema)在前。"""
    label = "SQL" if fmt == "sql" else "JSON-IR"
    return prompt + "\n\n" + FEEDBACK.format(
        fmt=label, bad=bad_output.strip()[:1200], msg=diag.msg)


# ============================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--pred", required=True,
                    help="首轮预测 jsonl（run_inference.py 的产物）")
    ap.add_argument("--fmt", choices=["sql", "ir"], required=True)
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--tables", action="append", required=True)
    ap.add_argument("--out", required=True)
    # ---- 受控变量：B/G/E 必须一致 ----
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--check-empty", action="store_true",
                    help="把空结果也当作需要修复（空结果守卫）")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=1024)
    # ---- 非受控 ----
    ap.add_argument("--grammar-dir", default=None,
                    help="约束解码:修复时同样受语法约束。不加的话修复"
                         "后可能重新引入 parse_error，四项归零保不住")
    ap.add_argument("--grammar-loose", action="store_true")
    ap.add_argument("--grammar-level", choices=["auto", "l3", "l4", "sql"],
                    default="auto",
                    help="sql=G 组:修复时沿用 F 组的按库 SQL 语法")
    ap.add_argument("--sqlite-dq", action="store_true",
                    help="诊断按 SQLite 双引号回退语义处理(与评分口径一致)")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="hf")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    eval_harness.SQLITE_DQ = args.sqlite_dq
    schemas = load_schemas(args.tables)
    recs = [json.loads(l) for l in Path(args.pred).open(encoding="utf-8")
            if l.strip()]
    if args.limit:
        recs = recs[:args.limit]
    diagnose = DIAGNOSE[args.fmt]

    bar = "=" * 68
    print(f"{bar}\n自我修正回路  fmt={args.fmt}  最多 {args.max_rounds} 轮\n{bar}")
    print(f"输入 {len(recs)} 条 | 空结果守卫 {'开' if args.check_empty else '关'}"
          + (f" | 约束解码 {'宽松档' if args.grammar_loose else '严格档'}"
             if args.grammar_dir else " | 无约束")
          + (" | 诊断按 SQLite 双引号语义" if args.sqlite_dq else ""))

    # 每条记录携带自己的 prompt。run_inference 没存 prompt，这里重建，
    # 保证与首轮完全一致。
    from build_sft_data import serialize_schema, build_prompt, load_tables
    tabs = load_tables(args.tables)
    label = " SQL" if args.fmt == "sql" else " JSON-IR"
    sch_cache = {}
    for r in recs:
        db = r["db_id"]
        if db not in sch_cache:
            sch_cache[db] = serialize_schema(tabs[db])
        r["_prompt"] = build_prompt(sch_cache[db], r["question"],
                                    r.get("evidence", ""), label)

    # ---- 首轮诊断 ----
    def db_of(r):
        p = Path(args.db_root) / r["db_id"] / f"{r['db_id']}.sqlite"
        return p if p.exists() else None

    pending = []
    stats0 = Counter()
    for r in recs:
        d = diagnose(r["pred"], schemas.get(r["db_id"]), db_of(r),
                     args.check_empty)
        r["_diag"] = d
        r["_rounds"] = 0
        stats0[d.kind or "ok"] += 1
        if not d.ok:
            pending.append(r)
    print(f"\n首轮诊断: {len(recs)-len(pending)} 条通过, "
          f"{len(pending)} 条需修复")
    for k, v in stats0.most_common():
        if k != "ok":
            print(f"    {k:<16}{v:>5}")

    if not pending:
        print("\n无需修复。")
    else:
        # ---- 加载模型（只在真的需要修复时加载）----
        gen = _make_generator(args)

        for rnd in range(1, args.max_rounds + 1):
            if not pending:
                break
            print(f"\n{bar}\n第 {rnd} 轮修复: {len(pending)} 条\n{bar}", flush=True)
            prompts = [build_feedback(r["_prompt"], r["pred"], r["_diag"],
                                      args.fmt) for r in pending]
            t0 = time.time()
            outs = gen(prompts, [r["db_id"] for r in pending])
            print(f"  生成完成 {time.time()-t0:.0f}s")

            still, fixed, worse = [], 0, 0
            for r, o in zip(pending, outs):
                d = diagnose(o, schemas.get(r["db_id"]), db_of(r),
                             args.check_empty)
                r["_rounds"] = rnd
                if d.ok:
                    # 只在修复成功时才替换 —— 修不好就保留原答案，
                    # 避免"越修越差"
                    r["pred"] = o
                    r["_diag"] = d
                    fixed += 1
                else:
                    r["_last_attempt"] = o
                    r["_diag"] = d
                    still.append(r)
                    worse += 1
            print(f"  修复成功 {fixed} 条，仍失败 {worse} 条")
            pending = still

    # ---- 写出 ----
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in recs:
            d = r.pop("_diag")
            r.pop("_prompt", None)
            r.pop("_last_attempt", None)
            r["repair_rounds"] = r.pop("_rounds")
            r["repair_final"] = "ok" if d.ok else d.kind
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_rep = sum(1 for r in recs if r["repair_rounds"] > 0)
    n_ok = sum(1 for r in recs if r["repair_final"] == "ok")
    print(f"\n{bar}")
    print(f"总计 {len(recs)} 条 | 触发修复 {n_rep} 条 | "
          f"最终通过诊断 {n_ok} ({n_ok/len(recs)*100:.2f}%)")
    print(f"→ {args.out}")
    print(f"\n下一步打分:")
    print(f"  python eval_harness.py --pred {args.out} \\")
    print(f"      --db-root {args.db_root} --tables {args.tables[0]} \\")
    print(f"      --static-check --name <组名> --out report.json")
    print(bar)


def _make_generator(args):
    """返回 (prompts, db_ids) -> texts 的函数。
    与 run_inference.py 用同样的解码参数与约束解码路径。"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_chat(ps):
        return [tok.apply_chat_template([{"role": "user", "content": p}],
                                        tokenize=False,
                                        add_generation_prompt=True) for p in ps]

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams
        kw = dict(model=args.model, trust_remote_code=True,
                  max_model_len=args.max_len, dtype="bfloat16")
        if args.lora:
            kw.update(enable_lora=True, max_lora_rank=64)
        llm = LLM(**kw)
        sp = SamplingParams(temperature=args.temperature,
                            max_tokens=args.max_new)
        lreq = None
        if args.lora:
            from vllm.lora.request import LoRARequest
            lreq = LoRARequest("adapter", 1, args.lora)

        def gen(ps, dbs=None):
            if args.grammar_dir:
                print("  ⚠ vLLM 后端的约束解码未接入，本轮修复无约束")
            outs = llm.generate(to_chat(ps), sp, lora_request=lreq)
            return [o.outputs[0].text.strip() for o in outs]
        return gen

    import torch
    from transformers import AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True)
    if args.lora:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, args.lora)
    m.eval()

    pool = None
    if args.grammar_dir:
        from run_inference import GrammarPool
        pool = GrammarPool(args.grammar_dir, tok, args.grammar_loose,
                           level=args.grammar_level,
                           full_vocab_size=int(m.config.vocab_size))

    def gen(ps, dbs=None):
        texts = to_chat(ps)
        n = len(texts)
        out = [None] * n
        bs = args.batch_size
        # 与 run_inference.py 同样的分组策略:每批同库，processor 每批新建
        if pool and dbs:
            groups = defaultdict(list)
            for i, d in enumerate(dbs):
                groups[d].append(i)
            batches = [(d, g[i:i + bs]) for d, g in sorted(groups.items())
                       for i in range(0, len(g), bs)]
        else:
            batches = [(None, list(range(i, min(i + bs, n))))
                       for i in range(0, n, bs)]

        done = 0
        for db_id, idxs in batches:
            chunk = [texts[k] for k in idxs]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=args.max_len).to("cuda")
            kw = {}
            if pool and db_id is not None:
                kw["logits_processor"] = [pool.processor(db_id)]
            with torch.no_grad():
                o = m.generate(**enc, max_new_tokens=args.max_new,
                               do_sample=args.temperature > 0,
                               temperature=args.temperature or None,
                               pad_token_id=tok.pad_token_id, **kw)
            for j, k in enumerate(idxs):
                new = o[j][enc["input_ids"].shape[1]:]
                out[k] = tok.decode(new, skip_special_tokens=True).strip()
            done += len(idxs)
            if done % 200 < bs:
                print(f"    [{done}/{n}]", flush=True)
        assert all(x is not None for x in out), "有样本未被处理"
        return out
    return gen


if __name__ == "__main__":
    main()
