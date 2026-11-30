# LoRA 权重

论文主实验共训练 6 份 LoRA 权重：SQL 与 IR 两种生成目标，各 3 个随机种子。每份约 646 MB，单独发布在 Hugging Face，不放入本代码仓库。

| 权重 | 生成目标 | 种子 | 使用该权重的组 |
|---|---|---|---|
| `lora_sql_s42` | SQL | 42 | A、B（BIRD 种子 42；Spider） |
| `lora_sql_s1337` | SQL | 1337 | A、B（BIRD 种子 1337） |
| `lora_sql_s2024` | SQL | 2024 | A、B（BIRD 种子 2024） |
| `lora_ir_s42` | IR | 42 | C、D、E（BIRD 种子 42；Spider） |
| `lora_ir_s1337` | IR | 1337 | D、E（BIRD 种子 1337） |
| `lora_ir_s2024` | IR | 2024 | D、E（BIRD 种子 2024） |

每份权重包含 `adapter_config.json`、`adapter_model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`run_config.json` 与 `train_log.jsonl`。

- 基座模型：Qwen2.5-Coder-7B-Instruct（需另行下载）。
- LoRA 设置：秩 64，缩放系数 128，dropout 0.05，作用于全部线性层；学习率 1×10⁻⁴，3 个 epoch，有效批大小 16，最大长度 4096。
- 训练配置与训练日志也存档在 `configs/` 中。

## 使用

推理时把 `adapter_config.json` 中的 `base_model_name_or_path` 换成本地基座模型路径，或直接用 `run_inference.py --model <基座路径> --lora <权重目录>`：

```bash
python run_inference.py --model <Qwen2.5-Coder-7B-Instruct 路径> --lora lora_ir_s42 \
    --data data/bird/dev.json --tables data/bird/dev_tables.json \
    --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --grammar-dir grammars/bird_dev_l4 --grammar-level l4 --out preds_d.jsonl
```

SQL 权重使用 `--fmt sql --max-new 512`，不加 `--grammar-dir`。

## 许可

CC BY-NC 4.0。
