"""语法编译耗时测试 —— 决定要不要预缓存。用法: python bench_grammar.py"""
import json
import os
import time
from pathlib import Path

import xgrammar as xgr
from transformers import AutoTokenizer

MODEL = os.environ["MODEL"]
GDIR = Path(os.environ["OUT"]) / "grammars"

print("加载 tokenizer ...")
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
t0 = time.time()
ti = xgr.TokenizerInfo.from_huggingface(tok)
compiler = xgr.GrammarCompiler(ti)
print(f"TokenizerInfo + Compiler 初始化: {time.time()-t0:.2f}s\n")

files = sorted(GDIR.glob("*.schema.json"))
files = [f for f in files if not f.name.endswith(".loose.schema.json")]
print(f"{'库':<26}{'KB':>7}{'编译秒':>9}")
print("-" * 44)
total = 0.0
for f in files:
    s = f.read_text(encoding="utf-8")
    t0 = time.time()
    try:
        compiler.compile_json_schema(s)
        dt = time.time() - t0
        total += dt
        print(f"{f.stem.replace('.schema',''):<26}{len(s)/1024:>7.1f}{dt:>9.2f}")
    except Exception as e:
        print(f"{f.stem.replace('.schema',''):<26}{len(s)/1024:>7.1f}   失败: {str(e)[:60]}")
print("-" * 44)
print(f"{'合计':<26}{'':>7}{total:>9.2f}s")
print(f"\n结论: {'需要预缓存(启动时一次性编译)' if total > 5 else '编译很快，按需编译即可'}")
