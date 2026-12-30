#!/bin/bash
# 补充实验队列（论文第 5 节）：
#   ① Spider 开发集种子 1337/2024 的 A、B、D、E 与 C 组（种子 42 见 queue_spider.sh、queue_sp_c.sh）
#   ② SQL 约束基线 F 组：BIRD 与 Spider 开发集 × 种子 42/1337/2024
# 推理参数与 queue_infer.sh、queue_spider.sh 逐项一致。每份预测按两种口径评分：
#   results/reports/report_X.json      旧口径（--static-check）
#   results/reports/dq/report_X.json   静态检查按 SQLite 双引号语义（--static-check --sqlite-dq）
# 路径约定同 setup_autodl.sh：$PROJ、$DATA、$OUT、$MODEL；权重目录 $W 默认为 $OUT/weights。
# 单步失败只记录不中断。语法先生成：
#   make_grammar.py ... --l4 --out $OUT/grammars_spider_l4（见 queue_spider.sh）
#   make_sql_grammar.py --tables <tables.json> --all --out $OUT/grammars_sql_{bird,spider}_v2
cd $PROJ
W=${W:-$OUT/weights}; S=$PROJ/results/reports; P=$OUT/preds; mkdir -p $S/dq $P
STB=$DATA/spider/tables.json; SDB=$DATA/spider/database; SDV=$DATA/spider/dev.json
BTB=$DATA/bird/dev_tables.json; BDB=$DATA/bird/dev_databases; BDV=$DATA/bird/dev.json
GR_SP=$OUT/grammars_spider_l4; GQ_SP=$OUT/grammars_sql_spider_v2; GQ_B=$OUT/grammars_sql_bird_v2
LOG=$OUT/queue_supp.log

step() { echo "===== $1  $(date '+%F %T') =====" | tee -a $LOG; }
run()  { "$@" >> $LOG 2>&1 || echo "!!!!! FAILED: $*" | tee -a $LOG; }
E() {  # E <pred> <name> <db_root> <tables>
  run python eval_harness.py --pred $1 --db-root $3 --tables $4 --static-check \
      --name $2 --out $S/report_$2.json
  run python eval_harness.py --pred $1 --db-root $3 --tables $4 --static-check --sqlite-dq \
      --name $2 --out $S/dq/report_$2.json
}

sp_main () {  # Spider A、B、D、E
  local s=$1
  step "SPIDER A/B seed $s"
  run python run_inference.py --model $MODEL --lora $W/lora_sql_s$s --data $SDV --tables $STB \
    --dataset spider_dev --split devood --fmt sql --backend hf --batch-size 8 --max-new 512 \
    --out $P/preds_sp_sqlsft_s$s.jsonl
  E $P/preds_sp_sqlsft_s$s.jsonl SP_A_sqlsft_s$s $SDB $STB
  run python repair_loop.py --model $MODEL --lora $W/lora_sql_s$s \
    --pred $P/preds_sp_sqlsft_s$s.jsonl --fmt sql --db-root $SDB --tables $STB \
    --max-rounds 2 --check-empty --backend hf --batch-size 8 --max-new 512 \
    --out $P/preds_sp_sqlrep_s$s.jsonl
  E $P/preds_sp_sqlrep_s$s.jsonl SP_B_sqlrep_s$s $SDB $STB
  step "SPIDER D/E seed $s"
  run python run_inference.py --model $MODEL --lora $W/lora_ir_s$s --data $SDV --tables $STB \
    --dataset spider_dev --split devood --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --grammar-dir $GR_SP --grammar-level l4 --out $P/preds_sp_irl4con_s$s.jsonl
  E $P/preds_sp_irl4con_s$s.jsonl SP_D_irl4con_s$s $SDB $STB
  run python repair_loop.py --model $MODEL --lora $W/lora_ir_s$s \
    --pred $P/preds_sp_irl4con_s$s.jsonl --fmt ir --db-root $SDB --tables $STB \
    --max-rounds 2 --check-empty --grammar-dir $GR_SP --grammar-level l4 \
    --backend hf --batch-size 8 --max-new 1536 --out $P/preds_sp_irl4rep_s$s.jsonl
  E $P/preds_sp_irl4rep_s$s.jsonl SP_E_irl4rep_s$s $SDB $STB
}

sql_con () {  # F 组：SQL 权重 + 按库 SQL 语法约束
  local s=$1
  step "SQL-C seed $s"
  run python run_inference.py --model $MODEL --lora $W/lora_sql_s$s --data $BDV --tables $BTB \
    --dataset bird_dev --split devin --fmt sql --backend hf --batch-size 8 --max-new 512 \
    --grammar-dir $GQ_B --grammar-level sql --out $P/preds_sqlcon_s$s.jsonl
  E $P/preds_sqlcon_s$s.jsonl F_sqlcon_s$s $BDB $BTB
  run python run_inference.py --model $MODEL --lora $W/lora_sql_s$s --data $SDV --tables $STB \
    --dataset spider_dev --split devood --fmt sql --backend hf --batch-size 8 --max-new 512 \
    --grammar-dir $GQ_SP --grammar-level sql --out $P/preds_sp_sqlcon_s$s.jsonl
  E $P/preds_sp_sqlcon_s$s.jsonl SP_F_sqlcon_s$s $SDB $STB
}

sp_c () {     # Spider C 组（IR 无约束）
  local s=$1
  step "SPIDER C seed $s"
  run python run_inference.py --model $MODEL --lora $W/lora_ir_s$s --data $SDV --tables $STB \
    --dataset spider_dev --split devood --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --out $P/preds_sp_irraw_s$s.jsonl
  E $P/preds_sp_irraw_s$s.jsonl SP_C_irraw_s$s $SDB $STB
}

for s in 1337 2024; do sp_main $s; done
for s in 42 1337 2024; do sql_con $s; done
for s in 1337 2024; do sp_c $s; done
step "DONE"
