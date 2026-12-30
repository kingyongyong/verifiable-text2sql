# 面向 Text-to-SQL 的可验证中间表示及受控对照研究

本仓库是论文《面向 Text-to-SQL 的可验证中间表示及受控对照研究》的代码、实验配置与原始结果。论文把大语言模型的生成目标由 SQL 改为词表封闭、编码唯一、可编译的 JSON 中间表示（JSON-IR），并以同一基座模型、3 个随机种子和 7 组配置，分离生成目标、语法约束与修复回路的作用；此外以受限视图语义为判据，对数据访问治理作了执行式评测。

论文中的全部表格与数据图都可以由 `results/` 中的原始结果在 CPU 上重算；只有重新训练与推理需要 GPU。

## 快速核对论文数字

```bash
pip install -r requirements.txt     # 仅 sqlglot
python paper_tables.py .            # 表 4、表 5、表 6 与 5.2～5.4 节文内数字
python diag_residual.py .           # 5.3 节：被拦截错误的去向、残留错误的成因、输出能否解析与编译
```

两条命令只读取 `results/reports/` 中的逐条报告，不需要下载数据集。

## 目录

| 位置 | 内容 |
|---|---|
| `sql_to_ir.py` | SQL → IR 转换器（基于 sqlglot 解析后递归下降）；传入模式时按 SQLite 双引号回退语义把字符串取值转为字面量节点 |
| `compiler.py` | IR → SQL 确定性编译器，4 种方言；`strict=True` 为严格模式，遇到未结构化的 SQL 原文片段即报错 |
| `ir_lint.py` | IR 规范形检查（V* 合法性规则、C1～C16 规范形规则） |
| `name_check.py` | 名字解析回验：空库 SQLite 预编译标注 SQL 与编译输出，检查列的表归属与标识符引号 |
| `coverage_report.py` | 表达力验证：解析、转换、严格编译、AST 往返、执行等价（表 1） |
| `audit_ir.py` | 闭集词表与原文片段审计，可导出约束解码用的 JSON Schema |
| `ir_serialize.py` | IR 的紧凑序列化（训练目标使用 compact 档） |
| `make_grammar.py` | 按数据库生成 L1～L4 约束语法（JSON Schema / GBNF） |
| `make_sql_grammar.py` | SQL 约束基线（F、G 组）的按库 EBNF 语法生成，以及标注 SQL 接受率验收 |
| `transpile_baseline.py` | IR 编译与 sqlglot 转译的方言对照与构造级检查（表 2） |
| `verify_dialects.py` | IR 编译到 4 种方言的成功率与可解析率 |
| `build_sft_data.py` | 由标注 SQL 与标注 IR 构造配对训练数据（提示模板与推理共用） |
| `train_lora.py` | LoRA 微调，训练结束时写出 `run_config.json` |
| `run_inference.py` | 批量推理，vLLM / transformers 两种后端，支持 xgrammar 约束解码（IR 的 JSON Schema 与 SQL 的 EBNF，`--grammar-level l4/sql`） |
| `repair_loop.py` | 诊断与修复回路（最多两轮）；论文采用 `--check-empty --sqlite-dq`，其中 `--sqlite-dq` 只影响 Spider 上的 SQL 路线 |
| `eval_harness.py` | 静态检查、执行比对与错误分类；论文使用 `--static-check --sqlite-dq` |
| `exec_only.py` | 对静态检查判错的样本补做执行比对，得到论文主指标标准执行准确率（EX） |
| `paper_tables.py` | 论文表 4、表 5、表 6 与 5.2～5.4 节文内数字 |
| `diag_residual.py` | 5.3 节：被拦截错误的去向、残留列归属错误的成因、输出能否解析与编译 |
| `paired_single.py` | 单次运行之间的配对比较，以及长度、延迟统计（表 7） |
| `supp_analysis.py` | 三种子汇总与各项检验的完整输出，3 种评分方式并列 |
| `agg_seeds.py`、`stat_paired.py`、`cmp_reports.py`、`merge_dq_reports.py` | 早期的汇总、配对检验、报告对比与合成脚本 |
| `diag_*.py`（其余） | 幻觉来源、引号歧义、语法接受率、AST 差异等归因分析 |
| `govern.py` | IR 层的 4 类治理算子 |
| `govern_bench_rw.py`、`govern_bench.py` | 数据访问治理的可执行评测（第 6 节，图 6） |
| `r1_failures.py` | 6.2 节：行级过滤中，正则改写（R1）在嵌套层上 72 个失败样本的逐一归因 |
| `make_policies.py`、`policies_*.json` | 按固定规则生成的治理策略及其存档 |
| `selftest_gb.py`、`test_govern.py` | 治理评测的合成自测与单元测试 |
| `bench_grammar.py`、`check_prompt_len.py` | 语法编译耗时、提示长度统计 |
| `ir_schema.json`、`ir_schema_l4.json`、`ir_vocab.json` | IR 闭集词表与约束语法的基础 Schema |
| `scripts/` | 论文实验实际使用的训练、推理、评测队列与 GPU 服务器环境脚本，见“训练与推理” |
| `figures/` | 图 1、2、5 与图 3、4、6 的绘制脚本 |
| `configs/` | 6 次训练的 `run_config.json`、`adapter_config.json` 与训练日志；IR 为修正训练语料后的重训版本，修正前的存于 `configs/v6_ir/` |
| `grammars/bird_dev_l4/`、`grammars/bird_dev_sql/` | BIRD 开发集 11 个库的 L4 约束语法与 SQL 约束语法 |
| `results/` | 论文所有表格与数据图的原始结果，说明见 `results/README.md` |
| `legacy/compiler_v2.py` | 与 sqlglot 转译对照之前的编译器，仅用于复现 4.2 节所述首次对照的结果 |
| `weights/` | LoRA 权重的发布说明（权重文件发布在 [ModelScope](https://modelscope.cn/models/kieron/verifiable-text2sql-lora)） |

脚本之间按模块名互相导入，请在仓库根目录下运行。

## 环境

```bash
pip install -r requirements.txt            # 仅 sqlglot，覆盖表达力验证、方言、治理与全部统计
pip install -r requirements-inference.txt  # 训练与推理
```

论文数字均在 sqlglot 30.15.0 下得到；AST 往返判定与方言转译的结果与 sqlglot 版本有关。约束解码使用 xgrammar 0.2.3。论文实验所用的 torch、transformers、peft 与 vllm 版本见 `requirements.lock`。基座模型为 Qwen2.5-Coder-7B-Instruct，请从 Hugging Face 或 ModelScope 下载，本仓库不包含基座模型。

## 数据

BIRD 与 Spider 请从官方渠道下载（https://bird-bench.github.io/ 、https://yale-lily.github.io/spider ），目录约定如下：

```
data/bird/{dev.json, dev_tables.json, dev_databases/, train.json, train_tables.json}
data/spider/{dev.json, train_spider.json, train_others.json, tables.json, database/}
```

BIRD 训练集的数据库文件体积较大，论文实验没有使用，因此表 1 中该行没有执行等价结果。`results/coverage/cov_*_l4.json` 已包含每条查询的标注 SQL、问题与标注 IR，复现表 1、表 2 时不需要重新转换。

## 复现论文中的表与图（CPU）

```bash
# 表 1：表达力验证（以 BIRD 开发集为例）与规范形检查
python coverage_report.py --data data/bird/dev.json --db-root data/bird/dev_databases \
    --tables data/bird/dev_tables.json --workers 8 --out cov_bird_dev_l4.json
python ir_lint.py results/coverage/cov_*_l4.json

# 4.1 节：名字解析回验（按 tables.json 建空库，对标注 SQL 与编译输出作 SQLite 预编译）
python name_check.py results/coverage/cov_*_l4.json \
    --tables data/bird/dev_tables.json --tables data/bird/train_tables.json \
    --tables data/spider/tables.json

# 表 2：IR 编译与 sqlglot 转译的对照
python transpile_baseline.py results/coverage/cov_*_l4.json \
    --tables data/bird/dev_tables.json --tables data/bird/train_tables.json \
    --tables data/spider/tables.json --out transpile_report.json
# 4.2 节所述首次对照的结果：改用 legacy/compiler_v2.py
mkdir -p /tmp/v2 && cp transpile_baseline.py /tmp/v2/ && cp legacy/compiler_v2.py /tmp/v2/compiler.py
python /tmp/v2/transpile_baseline.py results/coverage/cov_*_l4.json \
    --tables data/bird/dev_tables.json --tables data/bird/train_tables.json \
    --tables data/spider/tables.json --out transpile_report_compiler_v2.json

# 表 4、表 5、表 6 与 5.2～5.4 节
python paper_tables.py .
python diag_residual.py .
# 同一套统计的完整输出（3 种评分方式并列）
python supp_analysis.py --base results/reports --supp results/reports --v12 results/reports/v12

# 表 7 与 5.5 节：输出长度与延迟
OUT=results/reports python paired_single.py --cost A_sqlsft_s42                    # SQL
OUT=results/reports/v6_ir/dq python paired_single.py --cost D_irl4con_s42          # IR（修正训练语料之前的权重）
OUT=results/reports/dq python paired_single.py --cost C_irraw_s42 D_irl4con_s42    # 关闭与开启 L4 约束

# 图 3、图 4、图 6；图 1、图 2、图 5
python figures/plot_data_figures.py
python figures/redraw_figures.py
```

绘图脚本按 Windows 字体（Times New Roman、仿宋）度量文字，写出 SVG，并调用 Microsoft Edge 渲染 PNG。

## 数据访问治理评测（第 6 节，CPU）

```bash
python govern_bench_rw.py --selftest        # 合成语料自测，不需要任何数据

python make_policies.py --data data/bird/dev.json --tables data/bird/dev_tables.json \
    --db-root data/bird/dev_databases --out policies_bird_dev.json
python govern_bench_rw.py --data data/bird/dev.json --tables data/bird/dev_tables.json \
    --db-root data/bird/dev_databases --policies policies_bird_dev.json --out gb_bird_dev2.json

python r1_failures.py .                     # R1 失败样本的归因，需要两个数据集的开发集数据库
```

仓库中的 `policies_*.json` 是论文使用的策略文件，`results/governance/gb_*_dev2.json` 是论文使用的评测结果。

## 训练与推理（GPU）

`scripts/` 中保存了论文实验实际执行的命令，路径按 `scripts/setup_autodl.sh` 中的约定（`$PROJ`、`$DATA`、`$OUT`、`$MODEL`）。主要步骤：

```bash
# 1. 构造配对训练数据（SQL 与 IR 两份，样本一一对应）
python build_sft_data.py --cov results/coverage/cov_bird_train_l4.json \
    --cov results/coverage/cov_spider_train_l4.json --cov results/coverage/cov_spider_others_l4.json \
    --tables data/bird/train_tables.json --tables data/spider/tables.json \
    --raw-data data/bird/train.json --out $DATA/sft_l4

# 2. LoRA 微调：同一种子下，SQL 与 IR 两次训练只有训练文件、验证文件与输出路径不同
python train_lora.py --model $MODEL --data $DATA/sft_l4/sql_train.jsonl \
    --eval $DATA/sft_l4/sql_devin.jsonl --seed 42 --out $OUT/lora_sql_l4_s42
python train_lora.py --model $MODEL --data $DATA/sft_l4/ir_train.jsonl \
    --eval $DATA/sft_l4/ir_devin.jsonl --seed 42 --out $OUT/lora_ir_l4

# 3. 约束语法：IR 的 L4 与 SQL 的按库 EBNF
python make_grammar.py --ir-schema ir_schema.json --tables data/bird/dev_tables.json \
    --all --level 3 --l4 --out $OUT/grammars_l4 --validate results/coverage/cov_bird_dev_l4.json
python make_sql_grammar.py --ir-schema ir_schema.json --tables data/bird/dev_tables.json \
    --all --out $OUT/grammars_sql_bird_v2 --validate data/bird/dev.json
```

推理、修复与评测由下列队列脚本完成：

| 脚本 | 内容 |
|---|---|
| `scripts/queue_infer.sh`、`queue_seeds.sh` | BIRD 上的训练与推理 |
| `scripts/queue_spider.sh`、`queue_spider_ir.sh`、`queue_sp_c.sh` | Spider，种子 42 |
| `scripts/queue_supp.sh` | Spider 种子 1337、2024，以及 F 组 |
| `scripts/v7_queue.sh` | 修正 IR 训练语料后重训 3 个种子，并推理 C、D、E 组；论文的 C、D、E 组取自这里 |
| `scripts/v12_queue.sh` | G 组，以及按修正后的诊断重跑的 Spider B 组；论文的 G 组与 Spider B 组取自这里 |
| `scripts/repro_check.sh` | 核对复建的推理环境 |

逐条评分与主指标的计算：

```bash
python eval_harness.py --pred preds.jsonl --db-root data/bird/dev_databases \
    --tables data/bird/dev_tables.json --static-check --sqlite-dq --name X --out dq/report_X.json
python exec_only.py --workers 24 --db-root data/bird/dev_databases \
    --out-dir ex dq/report_X.detail.json
```

## 实验组、权重与结果文件

| 组 | 生成目标 | 语法约束 | 修复回路 | LoRA 权重 | 报告（`results/reports/v12/ex/`） |
|---|---|---|---|---|---|
| A | SQL | — | — | `lora_sql_s{42,1337,2024}` | `report_A_sqlsft_s*`、`report_SP_A_sqlsft*` |
| B | SQL | — | 两轮 | 同 A | `report_B_sqlrep_s*`、`report_SP_B_sqlrep_s*` |
| F | SQL | SQL 语法 | — | 同 A | `report_F_sqlcon_s*`、`report_SP_F_sqlcon_s*` |
| G | SQL | SQL 语法 | 两轮 | 同 A | `report_G_sqlconrep_s*`、`report_SP_G_sqlconrep_s*` |
| C | IR | — | — | `lora_ir_s{42,1337,2024}` | `report_C_irraw_s*`、`report_SP_C_irraw*` |
| D | IR | L4 | — | 同 C | `report_D_irl4con_s*`、`report_SP_D_irl4con*` |
| E | IR | L4 | 两轮 | 同 C | `report_E_irl4rep_s*`、`report_SP_E_irl4rep*` |

`SP_` 为 Spider，其余为 BIRD。Spider 种子 42 的 A、C、D、E 报告沿用无后缀的旧名（如 `report_SP_A_sqlsft`）。训练语料同时包含 BIRD 与 Spider 的训练集，两个开发集使用同一批权重；各组的约束与修复只在推理阶段施加，因此全部配置只对应 6 份权重。未经微调的基座模型在 BIRD 上的结果为 `report_A0_prompt`。

## 评分方式

论文以第 1 种为主指标，后两种只用于表 6 的敏感性分析：

1. **标准执行准确率（EX）**，`v12/ex/`：只按执行结果判定。静态检查的结论保留在 `static_category` 字段，仅用于错误分类。
2. **`GROUP BY` 覆盖校验计入评分**，`v12/dq/` 与 `dq/`：非聚合列未被 `GROUP BY` 完全覆盖即判错。Spider 开发集有 104 条标注查询自身不满足该规则。
3. **在第 2 种的基础上，双引号取值视为列引用**，`v12/nodq/` 与 `results/reports/` 根目录：即不加 `--sqlite-dq`，会把 Spider 风格的 `= "France"` 判为列名幻觉。

## 已知问题与局限

- 只有 SQLite 作了执行验证。其余 3 种方言只验证了编译、可解析性与构造级检查，尚未在真实数据库上比较执行结果。
- `compiler.py` 为 v4。v3 与 sqlglot 转译逐构造对照后，修正了非 SQLite 后端的若干方言错误（日期格式串、分页、类型名、精度、除零、`LIKE` 大小写等，见文件头），不改变任何 SQLite 输出。v4 补全了 SQLite 保留字表并给数字开头的标识符加引号；同时 `sql_to_ir.py` 修正了 CTE、派生表作用域内裸列被归到外层同名列的问题。这两处由 `name_check.py` 发现，共改变 2 条标注 IR 与 4 条 SQLite 输出，均不在训练集中，模型实验结果不受影响。
- AST 往返判据（`coverage_report.py` 的 `_normalize_ast`）去掉列限定符与表别名，不检查列的表归属；表归属由执行等价与 `name_check.py` 检查。
- Spider 有 3061 条标注 SQL 用双引号包裹字符串取值，依赖 SQLite 的容错行为。早期版本的转换器把这类写法保留为带引号的列节点，使 IR 训练语料带有缺陷：L4 约束下，模型只能补出真实存在的列名。当前版本（`sql_to_ir.py` 的 [FIX-17]）传入模式时把它们转为字符串字面量，`--legacy-dq` 可复现修正前的行为。IR 组已用修正后的数据重新训练，Spider 上的 D−C 由 −4.26 变为 +1.52 个百分点（标准 EX，见论文 5.4 节）；修正前的报告存于 `results/reports/v6_ir/` 与 `results/reports/v12/ex_v6ir/`，训练配置存于 `configs/v6_ir/`。
- L4 不检查列所属的表是否出现在 `FROM` 子句中，也不支持查询自身定义的派生表名与列名。
- `results/reports/report_c_l4*` 与 `report_d_l4v3*` 为不开启静态检查的早期评分，准确率不作为论文数字。

## 许可

- 代码：Apache License 2.0。
- LoRA 权重：CC BY-NC 4.0。
- `results/` 中包含 BIRD 与 Spider 的问题与 SQL，沿用其原始许可（CC BY-SA 4.0）。

## 引用

论文发表后补充。
