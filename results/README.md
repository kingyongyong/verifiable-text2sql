# 原始结果

表号、图号与节号对应论文《面向 Text-to-SQL 的可验证中间表示及受控对照研究》。

| 文件 | 用于 | 说明 |
|---|---|---|
| `coverage/cov_{bird_dev,bird_train,spider_dev,spider_train,spider_others}_l4.json` | 表 1、表 2 | `coverage_report.py` 的逐条输出：标注 SQL、问题、标注 IR、AST 往返与执行等价结果 |
| `dialect/transpile_report.json` | 表 2 | `transpile_baseline.py` 的输出，含各检查项的样例 |
| `dialect/transpile_report_compiler_v2.json` | 4.2 节“首次对照” | 同上，编译器为 `legacy/compiler_v2.py` |
| `dialect/dialect_report.json` | 4.2 节 | `verify_dialects.py` 的输出：IR 编译到 4 种方言的成功率与可解析率 |
| `reports/v12/ex/` | 表 4、表 5、图 3、图 4、5.2～5.3 节 | **论文主指标**：标准执行准确率（EX）口径的逐条报告，7 组 × 2 个数据集 × 3 个种子，另有未微调基线 `report_A0_prompt` |
| `reports/v12/dq/`、`reports/dq/` | 表 6 第（1）行 | `GROUP BY` 覆盖校验计入评分。`v12/dq/` 为 G 组与 Spider B 组，其余组在 `dq/` |
| `reports/v12/nodq/`、`reports/report_*` | 表 6 第（2）行、表 7 的 SQL 延迟 | 在上一种的基础上，双引号取值视为列引用。`v12/nodq/` 为 Spider 的 B、G 组，其余组在 `reports/` 根目录 |
| `reports/v12/ex_v6ir/` | 表 6 第（4）行、5.4 节 | IR 路线使用修正前训练语料时的报告（EX 口径） |
| `reports/v12/ex_olddiag/` | 5.4 节第（3）段 | Spider B 组使用旧诊断（按 SQL 标准解释双引号）时的报告（EX 口径） |
| `reports/v12/paper_tables.json` | 表 4、表 5、表 6 | `paper_tables.py` 的输出 |
| `reports/v6_ir/`（含 `dq/`） | 表 7 的 IR 延迟 | 修正 IR 训练语料之前的 C、D、E 组报告，文件名与现行报告相同 |
| `reports/report_c_l4.*`、`reports/report_d_l4v3.*` | 仅留存 | 修正前的权重上，关闭与开启 L4 约束时的延迟对照；未开启静态检查，准确率不作为论文数字 |
| `governance/gb_{bird,spider}_dev2.json(.txt)` | 图 6、6.2 节 | 数据访问治理评测（修正基线后的重跑结果） |

目录名中的 `v12`、`v6_ir` 是论文稿的版本号。以上方言结果均在 sqlglot 30.15.0 下得到。

## 文件格式

`*.detail.json` 为逐条评测结果，每条包含 `db_id`、`question`、`gold_sql`、`pred`、`pred_sql`、`category`（首个未通过的检查项）、`difficulty`、`out_tokens`、`latency_ms` 等字段；同名 `*.json` 为汇总。`v12/ex/` 中的 `static_category` 为静态检查的原始结论，仅用于错误分类：执行结果与标注查询一致的样本，即使未通过静态检查也计为正确。

## 评分口径

- BIRD 开发集共 1534 条，其中 2 条标注查询执行超时，不计分，分母为 1532；Spider 开发集分母为 1034。比较时剔除在任一参与比较的报告中标注查询执行失败的样本。
- 论文主指标由 `eval_harness.py --static-check --sqlite-dq` 评分后，再用 `exec_only.py` 对静态检查判错的样本补做执行比对得到。
- 3 种评分方式的区别见仓库根目录 `README.md` 的“评分方式”一节。
