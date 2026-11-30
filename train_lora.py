"""
LoRA 微调 (train_lora.py)
===========================

自包含，只依赖 transformers + peft + accelerate，不引入 LLaMA-Factory
(避免版本兼容问题，也便于把受控变量完全掌握在自己手里)。

**受控变量 —— A 组与 C 组必须逐字相同，只有 --data 不同**
  基座 / lora_rank / alpha / dropout / target_modules
  lr / epochs / batch / grad_accum / scheduler / warmup
  cutoff_len / seed / 是否只对 completion 计损失

**只对 completion 计算损失**
  prompt 部分的 label 置 -100。不这样做的话，模型会把大量算力花在
  "复述 schema"上，而 schema 占了输入的绝大部分 —— 这会严重稀释
  真正要学的 NL→SQL/IR 映射。

用法:
  # A 组（SQL 目标）
  python train_lora.py --model $MODEL \\
      --data $DATA/sft/sql_train.jsonl --eval $DATA/sft/ir_devin.jsonl \\
      --out $OUT/lora_sql

  # C 组（IR 目标）—— 除 --data/--out 外全部相同
  python train_lora.py --model $MODEL \\
      --data $DATA/sft/ir_train.jsonl --eval $DATA/sft/ir_devin.jsonl \\
      --out $OUT/lora_ir
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

# 必须在 import torch 之前设置：让 CUDA 分配器使用可扩展段，
# 大幅减少变长序列训练时的显存碎片。实测报告里 4.04 GiB 属于
# "reserved but unallocated"，就是碎片，这一行基本能全部回收。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------- 数据
class SFTData(Dataset):
    """prompt 部分 mask 掉，只对 completion 计损失。"""

    def __init__(self, path, tokenizer, cutoff_len, limit=0):
        self.tok = tokenizer
        self.cut = cutoff_len
        self.rows = []
        n_trunc = 0
        for line in Path(path).open(encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            self.rows.append((d["prompt"], d["completion"]))
            if limit and len(self.rows) >= limit:
                break
        # 预统计截断比例，训练前就该知道
        for p, c in self.rows[:2000]:
            if len(tokenizer(self._render(p, c))["input_ids"]) > cutoff_len:
                n_trunc += 1
        self.trunc_rate = n_trunc / min(len(self.rows), 2000)

    def _render(self, prompt, completion):
        msgs = [{"role": "user", "content": prompt}]
        head = self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True)
        return head + completion

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        prompt, completion = self.rows[i]
        msgs = [{"role": "user", "content": prompt}]
        head = self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True)
        head_ids = self.tok(head, add_special_tokens=False)["input_ids"]
        tail_ids = self.tok(completion + self.tok.eos_token,
                            add_special_tokens=False)["input_ids"]

        ids = head_ids + tail_ids
        # 只对 completion 计损失
        labels = [-100] * len(head_ids) + tail_ids[:]

        if len(ids) > self.cut:          # 从左侧截断，保住 completion
            over = len(ids) - self.cut
            ids, labels = ids[over:], labels[over:]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    """动态 padding 到 batch 内最长，不是 padding 到 cutoff_len。"""
    mx = max(len(b["input_ids"]) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        pad = mx - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        mask.append([1] * len(b["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask)}


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="训练 jsonl")
    ap.add_argument("--eval", default=None, help="验证 jsonl(可选)")
    ap.add_argument("--out", required=True, help="adapter 输出目录")
    # ---- 以下全部是受控变量，两组必须一致 ----
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--cutoff-len", type=int, default=4096)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    # ---- 非受控（不影响结果，只影响速度/日志）----
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 条(冒烟测试)")
    ap.add_argument("--log-steps", type=int, default=20)
    ap.add_argument("--save-steps", type=int, default=0, help=">0 时中途存档")
    args = ap.parse_args()

    set_seed(args.seed)
    from transformers import (AutoTokenizer, AutoModelForCausalLM,
                              get_cosine_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model

    bar = "=" * 68
    print(f"{bar}\nLoRA 微调\n{bar}")
    print(f"基座    : {args.model}")
    print(f"数据    : {args.data}")
    print(f"输出    : {args.out}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = SFTData(args.data, tok, args.cutoff_len, args.limit)
    print(f"\n训练样本: {len(ds)}  (截断率 {ds.trunc_rate*100:.2f}%)")
    if ds.trunc_rate > 0.01:
        print(f"  ⚠ 截断率超过 1%，考虑加大 --cutoff-len")

    ev = SFTData(args.eval, tok, args.cutoff_len) if args.eval else None
    if ev:
        print(f"验证样本: {len(ev)}")

    # ---- 模型 ----
    try:            # transformers 5.x 用 dtype，4.x 用 torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True)
    model.config.use_cache = False
    # use_reentrant=False 是 PEFT 场景的必需项：默认的 reentrant 实现
    # 与 LoRA 的 requires_grad 图不兼容，会导致 checkpointing 静默失效，
    # 显存看起来"开了也没省"。
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nLoRA r={args.lora_rank} alpha={args.lora_alpha}  "
          f"可训练 {trainable/1e6:.1f}M / {total/1e9:.2f}B "
          f"({trainable/total*100:.3f}%)")

    gc_on = getattr(model.base_model.model, "is_gradient_checkpointing", None)
    if gc_on is None:
        gc_on = getattr(model, "is_gradient_checkpointing", "未知")
    print(f"gradient checkpointing: {gc_on}")
    print(f"显存预算: 权重 {total*2/1e9:.1f}GB + LoRA梯度/优化器 "
          f"{trainable*10/1e9:.1f}GB ≈ {(total*2+trainable*10)/1e9:.1f}GB 静态，"
          f"余下留给激活值")

    # ---- 训练循环 ----
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id),
                    num_workers=2, drop_last=True)
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    sch = get_cosine_schedule_with_warmup(
        opt, int(total_steps * args.warmup_ratio), total_steps)

    print(f"\n有效 batch = {args.batch_size} × {args.grad_accum} = "
          f"{args.batch_size*args.grad_accum}")
    print(f"总优化步数 = {total_steps}  ({args.epochs} epoch)")
    print(f"\n{bar}\n开始训练\n{bar}", flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    logf = (Path(args.out) / "train_log.jsonl").open("w", encoding="utf-8")
    model.train()
    step, done, t0, acc_loss, oom_cnt = 0, False, time.time(), 0.0, 0

    for ep in range(math.ceil(args.epochs)):
        if done:
            break
        for i, batch in enumerate(dl):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            try:
                loss = model(**batch).loss / args.grad_accum
                loss.backward()
            except torch.OutOfMemoryError:
                seqlen = batch["input_ids"].shape[1]
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                oom_cnt += 1
                print(f"  ⚠ OOM @ step {step}, seq_len={seqlen}，跳过该 batch "
                      f"(累计 {oom_cnt} 次)", flush=True)
                if oom_cnt > 20:
                    print("  OOM 次数过多，请降低 --cutoff-len 或 --lora-rank")
                    raise
                continue
            acc_loss += loss.item()

            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sch.step(); opt.zero_grad()
                step += 1

                if step % args.log_steps == 0:
                    el = time.time() - t0
                    rec = {"step": step, "total": total_steps,
                           "loss": round(acc_loss / args.log_steps, 4),
                           "lr": sch.get_last_lr()[0],
                           "gpu_gb": round(torch.cuda.max_memory_allocated()/1e9, 1),
                           "elapsed_min": round(el / 60, 1),
                           "eta_min": round(el / step * (total_steps - step) / 60, 1)}
                    print(f"  step {step:>5}/{total_steps}  loss {rec['loss']:.4f}  "
                          f"lr {rec['lr']:.2e}  {rec['gpu_gb']}GB  "
                          f"ETA {rec['eta_min']:.0f}min", flush=True)
                    logf.write(json.dumps(rec) + "\n"); logf.flush()
                    acc_loss = 0.0

                if args.save_steps and step % args.save_steps == 0:
                    model.save_pretrained(f"{args.out}/ckpt-{step}")

                if step >= total_steps:
                    done = True
                    break

    # ---- 验证 loss ----
    if ev:
        model.eval()
        edl = DataLoader(ev, batch_size=args.batch_size, shuffle=False,
                         collate_fn=lambda b: collate(b, tok.pad_token_id))
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in edl:
                b = {k: v.to("cuda") for k, v in b.items()}
                tot += model(**b).loss.item(); n += 1
        print(f"\n验证 loss = {tot/max(n,1):.4f}  ppl = {math.exp(tot/max(n,1)):.2f}")

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    # 把受控变量存档，防止事后记不清两组是否一致
    (Path(args.out) / "run_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=1), encoding="utf-8")
    logf.close()

    print(f"\n{bar}")
    print(f"完成，耗时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"adapter → {args.out}")
    print(f"\n下一步推理:")
    print(f"  python run_inference.py --model {args.model} --lora {args.out} \\")
    print(f"      --data $DATA/bird/dev.json --tables $DATA/bird/dev_tables.json \\")
    print(f"      --fmt {'ir' if 'ir' in Path(args.data).stem else 'sql'} "
          f"--backend hf --out $OUT/preds_x.jsonl")
    print(bar)


if __name__ == "__main__":
    main()
