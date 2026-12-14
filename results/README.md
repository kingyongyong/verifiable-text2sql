# 原始结果

| 文件 | 用于 | 说明 |
|---|---|---|
| `coverage/cov_{bird_dev,bird_train,spider_dev,spider_train,spider_others}_l4.json` | 表 1、表 8、表 9 | `coverage_report.py` 的逐条输出：gold SQL、问题、gold IR、AST 往返与执行等价结果 |
| `reports/report_{A_sqlsft,B_sqlrep,C_irraw,D_irl4con,E_irl4rep}_s{42,1337,2024}.*` | 表 3、表 4、表 5、表 6、表 7、图 4 | BIRD 开发集 5 组配置 × 3 个种子（C、D、E 为修正 IR 训练语料后的重训权重） |
| `reports/report_F_sqlcon_s{42,1337,2024}.*` | 表 3、表 5、图 4 | BIRD 开发集 F 组（SQL 约束基线）× 3 个种子 |
| `reports/report_A0_prompt.*` | 5.1 节 | A0 组（未微调，仅提示） |
| `reports/report_SP_{A_sqlsft,B_sqlrep,C_irraw,D_irl4con,E_irl4rep}.*` | 5.3 节、表 5、图 3、图 4 | Spider 开发集 5 组（种子 42） |
| `reports/report_SP_{A_sqlsft,B_sqlrep,C_irraw,D_irl4con,E_irl4rep}_s{1337,2024}.*` | 同上 | Spider 开发集 5 组（种子 1337、2024） |
| `reports/report_SP_F_sqlcon_s{42,1337,2024}.*` | 5.3 节、表 5、图 3、图 4 | Spider 开发集 F 组 × 3 个种子 |
| `reports/dq/` | 论文全部模型实验数字 | 上述各报告的论文口径版本（`--static-check --sqlite-dq`）；原有报告由 `merge_dq_reports.py` 合成，补充实验在服务器上直接评分 |
| `reports/v6_ir/`（含 `dq/`） | 5.3 节前后对照、表 7 延迟 | 修正 IR 训练语料之前的 C、D、E 组报告，文件名与现行报告相同 |
| `reports/report_c_l4.*`、`reports/report_d_l4v3.*` | 5.6 节 | 修正前的权重上，同一批运行中关闭与开启 L4 约束时的延迟对照；这两份未开启静态校验，准确率不作为论文数字 |
| `governance/gb_{bird,spider}_dev2.json(.txt)` | 6.3 节、图 6 | 治理原语评测（修正基线后的重跑结果） |
| `dialect/dialect_report.json` | 表 8 | `verify_dialects.py` 的输出（v4 编译器，修正双引号取值后的 gold IR） |
| `dialect/transpile_report.json` | 表 8、表 9 | `transpile_baseline.py` 的输出（v4 编译器，修正双引号取值后的 gold IR，含各检查项的样例） |
| `dialect/transpile_report_compiler_v2.json` | 表 9“修正前” | 同上，编译器为 `legacy/compiler_v2.py` |

以上方言结果均在 sqlglot 30.15.0 下得到。

`*.detail.json` 为逐条评测结果，每条包含 `db_id`、`question`、`gold_sql`、`pred`、`pred_sql`、`category`（首个未通过的检查项）、`difficulty`、`out_tokens`、`latency_ms` 等字段；同名 `*.json` 为汇总。

评测口径：BIRD 开发集共 1534 条，2 条 gold 在 SQLite 上执行报错，不计分，分母为 1532；比较时剔除在任一参与比较的报告中 gold 报错的样本。除 `report_c_l4` 与 `report_d_l4v3` 外，`reports/` 下的报告均由 `eval_harness.py --static-check` 评分（旧口径），`reports/dq/` 下为 `--static-check --sqlite-dq`（论文口径：静态检查按 SQLite 双引号回退语义，见论文 5.1 节）。两种口径的准确率只在 Spider 上有明显差别。
