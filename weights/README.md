# LoRA 权重

论文主实验共训练 6 份 LoRA 权重：SQL 与 IR 两种生成目标，各 3 个随机种子。每份约 646 MB，单独发布在 ModelScope，不放入本代码仓库：

**https://modelscope.cn/models/kieron/verifiable-text2sql-lora**

```bash
pip install modelscope
# 只下载其中一份，例如 IR 生成目标、种子 42
modelscope download --model kieron/verifiable-text2sql-lora --include "lora_ir_s42/*" --local_dir ./weights
# 全部下载（约 3.9 GB）
modelscope download --model kieron/verifiable-text2sql-lora --local_dir ./weights
```

发布版各权重的 `adapter_config.json` 中 `base_model_name_or_path` 已设为 `Qwen/Qwen2.5-Coder-7B-Instruct`；`configs/` 中存档的是训练时的原始文件（服务器路径）。各文件的 SHA256 校验和见 ModelScope 仓库根目录的 `SHA256SUMS`。

2026 年 12 月起，3 份 IR 权重（`lora_ir_s*`）替换为修正训练语料后重新训练的版本（论文 5.4 节；训练配置见 `configs/`），与论文中 C、D、E 组的结果对应；修正前的 IR 权重保留在 ModelScope 仓库的历史提交中。SQL 权重未变。

| 权重 | 生成目标 | 种子 | 使用该权重的组 |
|---|---|---|---|
| `lora_sql_s42` | SQL | 42 | A、B、F、G（种子 42） |
| `lora_sql_s1337` | SQL | 1337 | A、B、F、G（种子 1337） |
| `lora_sql_s2024` | SQL | 2024 | A、B、F、G（种子 2024） |
| `lora_ir_s42` | IR | 42 | C、D、E（种子 42） |
| `lora_ir_s1337` | IR | 1337 | C、D、E（种子 1337） |
| `lora_ir_s2024` | IR | 2024 | C、D、E（种子 2024） |

训练池同时包含 BIRD 与 Spider 的训练集，BIRD 与 Spider 开发集上的实验使用同一批权重；F 组与 G 组在 SQL 权重上施加按库生成的 SQL 语法约束（`make_sql_grammar.py`），约束与修复都只在推理阶段施加。

每份权重包含 `adapter_config.json`、`adapter_model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`run_config.json` 与 `train_log.jsonl`。

- 基座模型：Qwen2.5-Coder-7B-Instruct（需另行下载）。
- LoRA 设置：秩 64，缩放系数 128，dropout 0.05，作用于全部线性层；学习率 1×10⁻⁴，3 个 epoch，有效批大小 16，最大长度 4096。
- 训练配置与训练日志也存档在 `configs/` 中。

## 使用

推理时用 `run_inference.py --model <基座路径> --lora <权重目录>`：

```bash
python run_inference.py --model <Qwen2.5-Coder-7B-Instruct 路径> --lora lora_ir_s42 \
    --data data/bird/dev.json --tables data/bird/dev_tables.json \
    --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --grammar-dir grammars/bird_dev_l4 --grammar-level l4 --out preds_d.jsonl
```

SQL 权重使用 `--fmt sql --max-new 512`，不加 `--grammar-dir`。

## 许可

CC BY-NC 4.0。
