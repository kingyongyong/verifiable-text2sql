# 训练配置存档

每次训练由 `train_lora.py` 在输出目录写出 `run_config.json`，此处原样存档，另附 peft 生成的 `adapter_config.json`。文件中的路径是训练服务器上的路径。

| 文件前缀 | 生成目标 | 种子 | 训练服务器上的输出目录 | 使用该权重的组 |
|---|---|---|---|---|
| `lora_sql_s42` | SQL | 42 | `lora_sql_l4_s42` | A、B（BIRD 种子 42；Spider） |
| `lora_sql_s1337` | SQL | 1337 | `lora_sql_l4_s1337` | A、B（BIRD 种子 1337） |
| `lora_sql_s2024` | SQL | 2024 | `lora_sql_l4_s2024` | A、B（BIRD 种子 2024） |
| `lora_ir_s42` | IR | 42 | `lora_ir_l4` | C、D、E（BIRD 种子 42；Spider） |
| `lora_ir_s1337` | IR | 1337 | `lora_ir_l4_s1337` | D、E（BIRD 种子 1337） |
| `lora_ir_s2024` | IR | 2024 | `lora_ir_l4_s2024` | D、E（BIRD 种子 2024） |

同一种子下，SQL 与 IR 两次训练的配置除 `data`、`eval`、`out` 三项外逐项相同，可用下面的命令核对：

```bash
python -c "
import json, sys
a, b = (json.load(open(p, encoding='utf-8')) for p in sys.argv[1:3])
print({k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)})
" configs/lora_sql_s42.run_config.json configs/lora_ir_s42.run_config.json
```

输出只应包含 `data`、`eval`、`out` 三项。
