# 训练配置存档

每次训练由 `train_lora.py` 在输出目录写出 `run_config.json`，此处原样存档，另附 peft 生成的 `adapter_config.json`。文件中的路径是训练服务器上的路径。

| 文件前缀 | 生成目标 | 种子 | 训练服务器上的输出目录 | 使用该权重的组 |
|---|---|---|---|---|
| `lora_sql_s42` | SQL | 42 | `lora_sql_l4_s42` | A、B（BIRD 种子 42；Spider） |
| `lora_sql_s1337` | SQL | 1337 | `lora_sql_l4_s1337` | A、B（BIRD 种子 1337） |
| `lora_sql_s2024` | SQL | 2024 | `lora_sql_l4_s2024` | A、B（BIRD 种子 2024） |
| `lora_ir_s42` | IR | 42 | `v7/lora_ir_v7_s42` | C、D、E（种子 42） |
| `lora_ir_s1337` | IR | 1337 | `v7/lora_ir_v7_s1337` | C、D、E（种子 1337） |
| `lora_ir_s2024` | IR | 2024 | `v7/lora_ir_v7_s2024` | C、D、E（种子 2024） |

IR 的 3 份为修正训练语料（`sql_to_ir.py` 的 [FIX-17]）后由 `scripts/v7_queue.sh` 重新训练的版本，训练数据为 `sft_l4_v7/ir_{train,devin}.jsonl`；修正前的 3 份配置与日志存于 `v6_ir/`。重训在另一台同型号（RTX 5090）服务器上进行，库版本与 `requirements.lock` 一致；重训前以修正前的 IR 数据、种子 42 复跑前 40 步，日志 `v6_ir/check_ir_s42_first40steps.train_log.jsonl` 中的损失与 `v6_ir/lora_ir_s42.train_log.jsonl` 逐位相同。

同一种子下，SQL 与 IR 两次训练的配置除 `data`、`eval`、`out` 以及基座模型的存放路径 `model` 外逐项相同（两台服务器上的基座模型为同一份 Qwen2.5-Coder-7B-Instruct，只是存放路径不同），可用下面的命令核对：

```bash
python -c "
import json, sys
a, b = (json.load(open(p, encoding='utf-8')) for p in sys.argv[1:3])
print({k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)})
" configs/lora_sql_s42.run_config.json configs/lora_ir_s42.run_config.json
```

输出只应包含 `data`、`eval`、`model`、`out` 四项；与 `v6_ir/` 中同种子的 IR 配置相比，只有 `data`、`eval`、`model`、`out` 不同。
