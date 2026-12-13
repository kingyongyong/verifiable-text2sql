#!/bin/bash
# 复现核对：用种子 42 复跑小批样本，与仓库归档的预测（report_*.detail.json 的 pred 字段）逐条比对。
# 用于检查复建的推理环境（版本见 requirements.lock）是否与论文实验一致。
#   Spider A（SQL）前 64 条：无约束时按自然顺序每 8 条一批，与全量运行的批次完全相同
#   Spider D（IR+L4）前 48 条：约束时按库分组，concert_singer 的 45 条全部在内，批次相同
#   BIRD  A（SQL）前 64 条
# 路径约定同 setup_autodl.sh：$PROJ（仓库根目录）、$DATA、$OUT、$MODEL；
# 权重目录 $W 默认为 $OUT/weights（ModelScope 下载的 lora_{sql,ir}_s{42,1337,2024}）。
# 2026-12 在 RTX 5090 上按 requirements.lock 复建环境后，三项均逐字相同。
set -e
cd $PROJ
W=${W:-$OUT/weights}; R=$OUT/repro; mkdir -p $R
STB=$DATA/spider/tables.json; SDV=$DATA/spider/dev.json
python run_inference.py --model $MODEL --lora $W/lora_sql_s42 --data $SDV --tables $STB \
  --dataset spider_dev --split devood --fmt sql --backend hf --batch-size 8 --max-new 512 \
  --limit 64 --out $R/sp_sqlsft_s42.jsonl
python run_inference.py --model $MODEL --lora $W/lora_ir_s42 --data $SDV --tables $STB \
  --dataset spider_dev --split devood --fmt ir --backend hf --batch-size 8 --max-new 1536 \
  --grammar-dir $OUT/grammars_spider_l4 --grammar-level l4 \
  --limit 48 --out $R/sp_irl4con_s42.jsonl
python run_inference.py --model $MODEL --lora $W/lora_sql_s42 --data $DATA/bird/dev.json \
  --tables $DATA/bird/dev_tables.json --dataset bird_dev --split devin --fmt sql --backend hf \
  --batch-size 8 --max-new 512 --limit 64 --out $R/bird_sqlsft_s42.jsonl
R=$R python - <<'EOF'
import json, os
R = os.environ["R"]
for new, old, db_filter in [("sp_sqlsft_s42", "report_SP_A_sqlsft", None),
                            ("sp_irl4con_s42", "report_SP_D_irl4con", "concert_singer"),
                            ("bird_sqlsft_s42", "report_A_sqlsft_s42", None)]:
    a = [json.loads(l) for l in open(f"{R}/{new}.jsonl", encoding="utf-8")]
    b = json.load(open(f"results/reports/{old}.detail.json", encoding="utf-8"))
    pairs = [(x, y) for x, y in zip(a, b) if db_filter is None or x["db_id"] == db_filter]
    assert all(x["question"] == y["question"] for x, y in pairs), "样本未对齐"
    diff = [i for i, (x, y) in enumerate(pairs) if x["pred"] != y["pred"]]
    print(f"{new}: {len(pairs) - len(diff)}/{len(pairs)} 逐字相同  不同: {diff[:10]}")
EOF
