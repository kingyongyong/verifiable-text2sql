"""
推理脚本 (run_inference.py)
=============================

用于 A0 / A / C / D 各组的批量推理，输出 eval_harness.py 可直接消费的 jsonl。

**关键设计:prompt 必须与训练数据逐字一致**
本脚本直接 import build_sft_data.py 的 serialize_schema / build_prompt，
不重新实现。任何 prompt 差异都会让 A0 与 A 不可比。

双后端:
  --backend vllm  (默认，快)
  --backend hf    (transformers，慢但兼容性好；vLLM 在新卡上装不上时的退路)

用法:
  # A0: 基座 prompted，输出 SQL
  python run_inference.py \\
      --model /root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct \\
      --data  /root/autodl-tmp/data/bird/dev.json \\
      --tables /root/autodl-tmp/data/bird/dev_tables.json \\
      --fmt sql --out preds_a0.jsonl

  # A/B: 加载 LoRA
  python run_inference.py --model <base> --lora /root/autodl-tmp/out/sql_lora --fmt sql ...

  # C/D: 输出 IR
  python run_inference.py --model <base> --lora <ir_lora> --fmt ir --out preds_c.jsonl
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_sft_data import serialize_schema, build_prompt, load_tables  # noqa: E402


FMT_LABEL = {"sql": " SQL", "ir": " JSON-IR"}


def load_questions(data_path, tables, limit=0):
    """读 BIRD/Spider dev.json，返回推理任务列表。"""
    rows = json.loads(Path(data_path).read_text(encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    tasks = []
    skipped = 0
    for i, row in enumerate(rows):
        db_id = row.get("db_id", "")
        if db_id not in tables:
            skipped += 1
            continue
        gold = row.get("SQL") or row.get("query") or row.get("sql") or ""
        tasks.append({
            "idx": i,
            "db_id": db_id,
            "question": row.get("question", ""),
            "evidence": row.get("evidence", "") or "",
            "gold_sql": " ".join(gold.split()),
            "difficulty": row.get("difficulty", ""),
        })
    if skipped:
        print(f"⚠ 跳过 {skipped} 条(tables.json 里没有对应 db_id)")
    return tasks


def build_prompts(tasks, tables, fmt):
    """schema 序列化按 db_id 缓存，避免重复计算。"""
    cache = {}
    out = []
    for t in tasks:
        if t["db_id"] not in cache:
            cache[t["db_id"]] = serialize_schema(tables[t["db_id"]])
        out.append(build_prompt(cache[t["db_id"]], t["question"],
                                t["evidence"], FMT_LABEL[fmt]))
    return out


def to_chat(prompts, tokenizer):
    """套 chat 模板。Instruct 模型必须走这一步，否则输出质量大幅下降。"""
    return [tokenizer.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False,
        add_generation_prompt=True) for p in prompts]


# ---------------------------------------------------------------- vLLM
def gen_vllm(model, lora, prompts, args):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    texts = to_chat(prompts, tok)

    kw = dict(model=model, trust_remote_code=True,
              max_model_len=args.max_len, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_util)
    if lora:
        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank)
    llm = LLM(**kw)

    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_new, n=args.n,
                        stop=["```\n\n", "\n\n问题:", "\n\nQuestion:"])

    lora_req = None
    if lora:
        from vllm.lora.request import LoRARequest
        lora_req = LoRARequest("adapter", 1, lora)

    t0 = time.time()
    outs = llm.generate(texts, sp, lora_request=lora_req)
    elapsed = time.time() - t0
    print(f"生成完成: {len(texts)} 条 / {elapsed:.1f}s = "
          f"{len(texts)/elapsed:.2f} 条/秒")

    res = []
    for o in outs:
        cands = [c.text.strip() for c in o.outputs]
        ntok = [len(c.token_ids) for c in o.outputs]
        res.append({"pred": cands[0], "cands": cands if args.n > 1 else None,
                    "out_tokens": ntok[0],
                    "latency_ms": elapsed * 1000 / len(texts)})
    return res


# ---------------------------------------------------------------- transformers
class GrammarPool:
    """按 db_id 缓存已编译的语法。

    编译一份语法要秒级，1534 条样本若每条都编译会完全不可用。
    而 BIRD dev 只有 11 个库 —— 按 db_id 分组后每库只编译一次。
    """

    def __init__(self, grammar_dir, tokenizer, loose=False, level="auto", full_vocab_size=None):
        """level: auto | l3 | l4

        ⚠️ make_grammar.py 在同一目录下产出多档语法:
             <db>.schema.json        L3(表名列名绑库)
             <db>.l4.schema.json     L4(每表列 enum，列归属受约束)
             <db>.loose.schema.json  宽松档
        早期版本固定读 .schema.json —— 指定 --grammar-dir grammars_l4 时
        实际加载的仍是 L3 档。实测 D-L4 有 80.4% 的归属错本该被 L4 语法
        拒绝却出现在输出里，根因就在这。
        auto = 目录里有 L4 档就用 L4，否则回退 L3。
        """
        import xgrammar as xgr
        self.xgr = xgr
        self.dir = Path(grammar_dir)
        if level == "sql":
            # SQL 约束基线：make_sql_grammar.py 产出的 xgrammar EBNF
            self.suffix = ".sql.ebnf"
        elif loose:
            self.suffix = ".loose.schema.json"
        elif level == "l3":
            self.suffix = ".schema.json"
        elif level == "l4":
            self.suffix = ".l4.schema.json"
        else:
            has_l4 = any(self.dir.glob("*.l4.schema.json"))
            self.suffix = ".l4.schema.json" if has_l4 else ".schema.json"
        print(f"  语法档位: {self.suffix}")
        t0 = time.time()
        # The mask width must equal the model's lm_head dimension, not the
        # tokenizer's vocabulary size. Qwen2.5 pads lm_head to 152064 while
        # the tokenizer reports 151665; the gap is unmaskable and, under a
        # tight grammar, gets sampled and crashes the matcher.
        if full_vocab_size:
            info = xgr.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=full_vocab_size)
        else:
            info = xgr.TokenizerInfo.from_huggingface(tokenizer)
        print("  vocab: tokenizer=%d  model=%s  mask=%d"
              % (len(tokenizer), full_vocab_size, info.vocab_size))
        self.compiler = xgr.GrammarCompiler(info)
        print(f"  语法编译器初始化 {time.time()-t0:.1f}s")
        self.cache = {}

    def get(self, db_id):
        if db_id not in self.cache:
            f = self.dir / f"{db_id}{self.suffix}"
            if not f.exists():
                raise FileNotFoundError(
                    f"缺少语法文件 {f}，请先跑 make_grammar.py --all")
            t0 = time.time()
            if self.suffix.endswith(".ebnf"):
                self.cache[db_id] = self.compiler.compile_grammar(
                    f.read_text(encoding="utf-8"))
            else:
                self.cache[db_id] = self.compiler.compile_json_schema(
                    f.read_text(encoding="utf-8"))
            print(f"  编译语法 {db_id}: {time.time()-t0:.1f}s", flush=True)
        return self.cache[db_id]

    def processor(self, db_id):
        """每次生成都要新建 —— LogitsProcessor 内部有状态机，不可复用。"""
        from xgrammar.contrib.hf import LogitsProcessor
        return LogitsProcessor(self.get(db_id))


def gen_hf(model, lora, prompts, args, db_ids=None):
    """transformers 后端。支持 xgrammar 约束解码(D 组)。"""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True,
                                        padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        m = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True)
    if lora:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, lora)
    m.eval()

    texts = to_chat(prompts, tok)
    pool = None
    if args.grammar_dir:
        pool = GrammarPool(args.grammar_dir, tok, args.grammar_loose,
                           level=args.grammar_level,
                           full_vocab_size=int(
                               getattr(m.config, "vocab_size", 0)
                               or m.get_output_embeddings().weight.shape[0]))

    # 约束解码时必须按 db_id 分组:① 每库语法只编译一次 ②同一 batch 必须同库
    # (一个 LogitsProcessor 对应一份语法，混库会用错约束)
    n = len(texts)
    res = [None] * n
    bs = args.batch_size

    if pool and db_ids:
        groups = defaultdict(list)
        for i, d in enumerate(db_ids):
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
            # LogitsProcessor 内含状态机，每个 batch 必须新建
            kw["logits_processor"] = [pool.processor(db_id)]

        t0 = time.time()
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=args.max_new,
                             do_sample=args.temperature > 0,
                             temperature=args.temperature or None,
                             top_p=args.top_p if args.temperature > 0 else None,
                             pad_token_id=tok.pad_token_id, **kw)
        dt = (time.time() - t0) * 1000 / len(chunk)
        for j, k in enumerate(idxs):
            new = out[j][enc["input_ids"].shape[1]:]
            res[k] = {"pred": tok.decode(new, skip_special_tokens=True).strip(),
                      "cands": None,
                      "out_tokens": int((new != tok.pad_token_id).sum()),
                      "latency_ms": dt}
        done += len(idxs)
        if done % 200 < bs:
            print(f"  [{done}/{n}]", flush=True)
    assert all(r is not None for r in res), "有样本未被处理"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="基座模型路径")
    ap.add_argument("--lora", default=None, help="LoRA adapter 路径(A0 不填)")
    ap.add_argument("--data", required=True, help="dev.json")
    ap.add_argument("--tables", action="append", required=True, help="tables.json")
    ap.add_argument("--fmt", choices=["sql", "ir"], default="sql")
    ap.add_argument("--out", default="preds.jsonl")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--split", default="", help="标记为 devin/devood，写入结果")
    ap.add_argument("--dataset", default="", help="标记数据集名，写入结果")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条(调试用)")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=1, help=">1 用于自洽性采样(F组)")
    ap.add_argument("--grammar-dir", default=None,
                    help="约束解码：make_grammar.py 产出的目录。"
                         "开启后按 db_id 选用对应库的语法，"
                         "非法列名/函数/结构在语法上不可达(D 组)")
    ap.add_argument("--grammar-loose", action="store_true",
                    help="用宽松档语法(允许 CTE 派生名，但列名封闭性失效)")
    ap.add_argument("--grammar-level", choices=["auto", "l3", "l4", "sql"],
                    default="auto",
                    help="约束级别。auto=目录里有 L4 档就用 L4。"
                         "做 L3/L4 对照实验时显式指定；"
                         "sql=SQL 约束基线(make_sql_grammar.py 的 .sql.ebnf)")
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8, help="仅 hf 后端")
    ap.add_argument("--dump-prompt", action="store_true",
                    help="只打印第一条 prompt 就退出(检查模板用)")
    args = ap.parse_args()

    tables = load_tables(args.tables)
    tasks = load_questions(args.data, tables, args.limit)
    prompts = build_prompts(tasks, tables, args.fmt)
    print(f"任务 {len(tasks)} 条 | schema {len(tables)} 个库 | "
          f"格式 {args.fmt} | 后端 {args.backend}"
          + (f" | 约束解码 {'宽松档' if args.grammar_loose else '严格档'}"
             if args.grammar_dir else ""))

    if args.dump_prompt:
        print("\n" + "=" * 70 + "\n第一条 prompt:\n" + "=" * 70)
        print(prompts[0])
        print("=" * 70)
        print(f"gold: {tasks[0]['gold_sql']}")
        return

    if args.backend == "hf":
        outs = gen_hf(args.model, args.lora, prompts, args,
                      db_ids=[t["db_id"] for t in tasks])
    else:
        if args.grammar_dir:
            print("⚠ vLLM 后端的约束解码未接入，请用 --backend hf")
        outs = gen_vllm(args.model, args.lora, prompts, args)

    with Path(args.out).open("w", encoding="utf-8") as f:
        for t, o in zip(tasks, outs):
            rec = {
                "db_id": t["db_id"], "question": t["question"],
                "gold_sql": t["gold_sql"], "pred": o["pred"],
                "pred_type": args.fmt,
                "difficulty": t["difficulty"],
                "out_tokens": o["out_tokens"],
                "latency_ms": round(o["latency_ms"], 1),
            }
            if args.split:
                rec["split"] = args.split
            if args.dataset:
                rec["dataset"] = args.dataset
            if o.get("cands"):
                rec["cands"] = o["cands"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n已写入 {args.out} ({len(tasks)} 条)")
    print("\n前 2 条预览:")
    for t, o in list(zip(tasks, outs))[:2]:
        print(f"  Q: {t['question'][:70]}")
        print(f"  gold: {t['gold_sql'][:90]}")
        print(f"  pred: {o['pred'][:90]}\n")
    print(f"下一步:\n  python eval_harness.py --pred {args.out} \\\n"
          f"      --db-root <数据库目录> --tables {args.tables[0]} \\\n"
          f"      --name <组名> --out report.json")


if __name__ == "__main__":
    main()
