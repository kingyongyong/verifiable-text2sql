# 可验证 Text-to-SQL：闭集中间表示、语法层约束与编译前治理

本仓库是论文《面向部署保证的可验证 Text-to-SQL：闭集中间表示、语法层约束与编译前治理》的代码、实验配置与原始结果。论文把 Text-to-SQL 的生成目标由 SQL 改为封闭、规范、可编译的 JSON 中间表示（IR）：模型在约束解码下生成 IR，确定性编译器把 IR 翻译为 SQLite、MySQL、PostgreSQL 与 SQL Server，数据访问治理算子直接作用于 IR。

论文中的全部表格与数据图都可以由 `results/` 中的原始结果在 CPU 上重算；只有重新训练与推理需要 GPU。

## 目录

| 位置 | 内容 |
|---|---|
| `sql_to_ir.py` | SQL → IR 转换器（基于 sqlglot 解析后递归下降）；传入模式时按 SQLite 双引号回退语义把字符串取值转为字面量节点 |
| `compiler.py` | IR → SQL 确定性编译器，4 种方言；`strict=True` 时拒绝任何原文透传节点 |
| `ir_lint.py` | IR 规范形检查（V* 合法性规则、C1–C16 规范形规则） |
| `name_check.py` | 名字解析回验：空库 SQLite 预编译 gold 与编译输出，检查列的表归属与标识符引号 |
| `coverage_report.py` | 表达力验证：解析、转换、严格编译、AST 往返、执行等价（论文表 1） |
| `audit_ir.py` | 闭集词表与原文透传审计，可导出约束解码用的 JSON Schema |
| `ir_serialize.py` | IR 的紧凑序列化（训练目标使用 compact 档） |
| `make_grammar.py` | 按数据库生成 L1–L4 约束语法（JSON Schema / GBNF） |
| `make_sql_grammar.py` | SQL 约束基线（F 组）的按库 EBNF 语法生成与 gold 接受率验收（论文 5.4 节） |
| `verify_dialects.py` | IR 编译到 4 种方言的成功率、可解析率与需改写比例（论文表 8） |
| `transpile_baseline.py` | IR 编译与 sqlglot 转译的方言对照与构造级检查（论文表 8、表 9） |
| `build_sft_data.py` | 由 gold SQL 与 gold IR 构造配对训练数据（提示模板与推理共用） |
| `train_lora.py` | LoRA 微调，训练结束时写出 `run_config.json` |
| `run_inference.py` | 批量推理，vLLM / transformers 两种后端，支持 xgrammar 约束解码（IR 的 JSON Schema 与 SQL 的 EBNF，`--grammar-level l4/sql`） |
| `repair_loop.py` | 静态校验失败时的修复回路（最多两轮） |
| `eval_harness.py` | 执行准确率与错误分类评测；论文所有组均使用 `--static-check --sqlite-dq`（静态检查按 SQLite 双引号回退语义，见论文 5.1 节） |
| `agg_seeds.py` | 三种子汇总、逐种子 McNemar 检验与跨种子 *t* 检验（论文表 3、表 4、表 6） |
| `paired_single.py` | 单次运行之间的配对比较（C−A、D−C 等）与长度、延迟统计（论文表 7） |
| `supp_analysis.py` | BIRD 与 Spider 三种子汇总、2×2 对照（表 3 的 F 行、表 5、5.3 节），两种评分口径并列 |
| `merge_dq_reports.py` | 由原报告与 `--sqlite-dq` 重评报告合成论文口径报告（`results/reports/dq/`） |
| `stat_paired.py`、`cmp_reports.py` | 早期的配对检验与报告对比脚本 |
| `diag_*.py` | 论文中各项归因分析（幻觉来源、引号歧义、语法洞、AST 差异等） |
| `govern.py` | IR 层的 4 类治理算子 |
| `govern_bench_rw.py`、`govern_bench.py` | 治理原语的可执行评测（论文第 6 节，图 6） |
| `make_policies.py`、`policies_*.json` | 按固定规则生成的治理策略及其存档 |
| `selftest_gb.py`、`test_govern.py` | 治理评测的合成自测与单元测试 |
| `bench_grammar.py`、`check_prompt_len.py` | 语法编译耗时、提示长度统计 |
| `ir_schema.json`、`ir_schema_l4.json`、`ir_vocab.json` | IR 闭集词表与约束语法的基础 Schema |
| `scripts/` | 论文实验实际使用的训练、推理、评测队列与 GPU 服务器环境脚本；`queue_supp.sh` 为 Spider 补种子与 SQL 约束基线，`v7_queue.sh` 为修正 IR 训练语料后的 IR 三种子重训与 C/D/E 推理评测，`repro_check.sh` 用于核对复建的推理环境 |
| `figures/` | 图 1、2、5 的绘制脚本与图 3、4、6 的数据图脚本 |
| `configs/` | 6 次训练的 `run_config.json`、`adapter_config.json` 与训练日志；IR 为修正训练语料后的重训版本，修正前的存于 `configs/v6_ir/` |
| `grammars/bird_dev_l4/` | BIRD 开发集 11 个库的 L4 约束语法 |
| `grammars/bird_dev_sql/` | BIRD 开发集 11 个库的 SQL 约束语法（F 组） |
| `results/` | 论文所有表格与数据图的原始结果，说明见 `results/README.md` |
| `legacy/compiler_v2.py` | 与 sqlglot 转译对照之前的编译器，仅用于复现表 9 的“修正前”一列 |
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

`results/coverage/cov_*_l4.json` 已包含每条查询的 gold SQL、问题与 gold IR，复现表 1、表 7、表 8 时不需要重新转换。

## 复现论文中的表与图（CPU）

```bash
# 表 1：表达力验证（以 BIRD 开发集为例）
python coverage_report.py --data data/bird/dev.json --db-root data/bird/dev_databases \
    --tables data/bird/dev_tables.json --workers 8 --out cov_bird_dev_l4.json

# 表 1 注：名字解析回验（按 tables.json 建空库，对 gold 与编译输出做 SQLite 预编译）
python name_check.py results/coverage/cov_*_l4.json \n    --tables data/bird/dev_tables.json --tables data/bird/train_tables.json \n    --tables data/spider/tables.json

# 表 3、表 4、表 6：BIRD 三种子汇总与配对检验（论文口径报告在 results/reports/dq/）
OUT=results/reports/dq python agg_seeds.py

# 表 3 的 F 行、表 5（2×2 对照）、5.3 节 Spider 三种子结果（两种评分口径并列输出）
python supp_analysis.py --base results/reports --supp results/reports

# 单次运行的配对比较，以及表 7 的长度与延迟
OUT=results/reports/dq python paired_single.py --grid --cost C_irraw_s42 D_irl4con_s42
OUT=results/reports/v6_ir/dq python paired_single.py --cost D_irl4con_s42   # 修正前的 D 组（表 7 的延迟）
OUT=results/reports python paired_single.py --cost A_sqlsft_s42 c_l4 d_l4v3

# 表 8：IR 编译到 4 种方言
python verify_dialects.py results/coverage/cov_*_l4.json --out dialect_report.json

# 表 8、表 9：IR 编译与 sqlglot 转译的对照
python transpile_baseline.py results/coverage/cov_*_l4.json \
    --tables data/bird/dev_tables.json --tables data/bird/train_tables.json \
    --tables data/spider/tables.json --out transpile_report.json
# 表 9 的“修正前”一列：用 legacy/compiler_v2.py（与 sqlglot 转译对照之前的编译器）
mkdir -p /tmp/v2 && cp transpile_baseline.py /tmp/v2/ && cp legacy/compiler_v2.py /tmp/v2/compiler.py
python /tmp/v2/transpile_baseline.py results/coverage/cov_*_l4.json \
    --tables data/bird/dev_tables.json --tables data/bird/train_tables.json \
    --tables data/spider/tables.json --out transpile_report_compiler_v2.json

# 图 3、图 4、图 6（读取 results/reports/dq 与 results/governance）
python figures/plot_data_figures.py
# 图 1、图 2、图 5
python figures/redraw_figures.py
```

图按《计算机科学》图形规范绘制为黑白图（汉字仿宋、西文 Times New Roman、6.5 磅）。画图脚本按 Windows 字体（Times New Roman、仿宋）度量文字，并调用 Microsoft Edge 把 SVG 渲染为 PNG。

## 治理评测（第 6 节，CPU）

```bash
python govern_bench_rw.py --selftest        # 合成语料自测，不需要任何数据

python make_policies.py --data data/bird/dev.json --tables data/bird/dev_tables.json \
    --db-root data/bird/dev_databases --out policies_bird_dev.json
python govern_bench_rw.py --data data/bird/dev.json --tables data/bird/dev_tables.json \
    --db-root data/bird/dev_databases --policies policies_bird_dev.json --out gb_bird_dev2.json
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

# 3. 约束语法（L4）
python make_grammar.py --ir-schema ir_schema.json --tables data/bird/dev_tables.json \
    --all --level 3 --l4 --out $OUT/grammars_l4 --validate results/coverage/cov_bird_dev_l4.json

# SQL 约束基线（F 组）的按库 EBNF 语法
python make_sql_grammar.py --ir-schema ir_schema.json --tables data/bird/dev_tables.json \
    --all --out $OUT/grammars_sql_bird_v2 --validate data/bird/dev.json

# 4. 推理、修复与评测：见 scripts/queue_infer.sh（BIRD）、scripts/queue_spider*.sh（Spider 种子 42）
#    与 scripts/queue_supp.sh（Spider 种子 1337/2024、F 组）；论文的 C/D/E 组（IR）取自
#    scripts/v7_queue.sh（修正训练语料后重训 IR 三种子并推理）；scripts/repro_check.sh 核对复建的环境
```

## 实验组、权重与结果文件

| 组 | 生成目标 | 语法约束 | 修复回路 | LoRA 权重 | BIRD 结果 | Spider 结果 |
|---|---|---|---|---|---|---|
| A0 | SQL | — | — | 不微调 | `report_A0_prompt` | — |
| A | SQL | — | — | `lora_sql_s{42,1337,2024}` | `report_A_sqlsft_s*` | `report_SP_A_sqlsft*` |
| B | SQL | — | 两轮 | 同 A | `report_B_sqlrep_s*` | `report_SP_B_sqlrep*` |
| C | IR | — | — | `lora_ir_s{42,1337,2024}` | `report_C_irraw_s*` | `report_SP_C_irraw*` |
| D | IR | L4 | — | `lora_ir_s{42,1337,2024}` | `report_D_irl4con_s*` | `report_SP_D_irl4con*` |
| E | IR | L4 | 两轮 | 同 D | `report_E_irl4rep_s*` | `report_SP_E_irl4rep*` |
| F | SQL | SQL 语法（按库） | — | 同 A | `report_F_sqlcon_s*` | `report_SP_F_sqlcon_s*` |

训练池同时包含 BIRD 与 Spider 的训练集，两个开发集使用同一批权重。Spider 种子 42 的 A～E 报告沿用无后缀的旧名（如 `report_SP_A_sqlsft`），种子 1337、2024 带 `_s1337`、`_s2024` 后缀。IR 组（C、D、E）的权重与报告均为修正训练语料后的版本，修正前的报告存于 `results/reports/v6_ir/`。各组的区别只在推理阶段（生成目标之外，是否加约束、是否修复），因此全部配置只对应 6 份权重。

`results/reports/` 为旧口径（`--static-check`）报告，`results/reports/dq/` 为论文口径（`--static-check --sqlite-dq`）报告；两种口径的差别只在 Spider 上明显，见下节。

## 已知问题与局限

- 只有 SQLite 做了执行验证。其余 3 种方言只验证了编译、可解析性与构造级检查（`transpile_baseline.py`），尚未在真实数据库上比较执行结果。
- `compiler.py` 为 v4。v3 与 sqlglot 转译逐构造对照后，修正了非 SQLite 后端的若干方言错误（日期格式串、分页、类型名、精度、除零、`LIKE` 大小写等，见文件头），不改变任何 SQLite 输出。v4 补全了 SQLite 保留字表并给数字开头的标识符加引号；同时 `sql_to_ir.py` 修正了 CTE/派生表作用域内裸列被归到外层同名列的问题。这两处由 `name_check.py` 发现，共改变 2 条 gold IR 与 4 条 SQLite 输出，均不在训练集中，模型实验结果不受影响（见论文第 4 节）。`results/coverage/` 为修正后的版本。
- AST 往返判据（`coverage_report.py` 的 `_normalize_ast`）去掉列限定符与表别名，不检查列的表归属；表归属由执行等价与 `name_check.py` 检查。
- Spider 的部分 gold SQL（3061 条）用双引号包裹字符串值，依赖 SQLite 的容错行为。早期版本的转换器把这类写法保留为带引号的列节点，使 IR 训练语料带有缺陷：无约束时这些列节点在 SQLite 上按字符串执行，L4 约束下则被改写为引用真实列的比较式，Spider 上的 D−C 为 −4.74。当前版本（`sql_to_ir.py` 的 [FIX-17]）传入模式时把它们转为字符串字面量，`coverage_report.py` 的 AST 判据加了对称的归一化规则，表 1 的数字不变；`--legacy-dq` 可复现修正前的报告。论文的 IR 组已用修正后的数据重新训练，修正前后的对照见论文 5.3 节，修正前的报告与训练配置分别存于 `results/reports/v6_ir/` 与 `configs/v6_ir/`。
- 评测口径：`eval_harness.py` 的静态检查默认把双引号标识符一律当作列引用，会把 Spider 风格的 `= "France"` 判为列名幻觉。论文使用 `--sqlite-dq`，按 SQLite 语义把不带表限定、不是库中列名的双引号标识符视为字符串、交给执行判定；不加时 Spider 上 SQL 组会被大量误判，E−B 被严重高估（见论文 5.1 节）。BIRD 上两种口径的准确率相同。
- `results/reports/report_c_l4*` 与 `report_d_l4v3*` 为不开启静态校验的早期评分，论文只用它们比较修正前的权重上约束解码开启与关闭时的延迟。

## 许可

- 代码：Apache License 2.0。
- LoRA 权重：CC BY-NC 4.0。
- `results/` 中包含 BIRD 与 Spider 的问题与 SQL，沿用其原始许可（CC BY-SA 4.0）。

## 引用

论文发表后补充。
