#!/bin/bash
# v7 主队列：修正双引号取值缺陷([FIX-17])后重训 IR 组 3 个种子，再推理并评分 C/D/E 组。
# 参数与原脚本逐项一致：
#   训练        = scripts/queue_seeds.sh（train_lora.py 默认超参，与 configs/lora_ir_s*.run_config.json 相同）
#   BIRD D/E    = scripts/queue_infer.sh 的 run_d；BIRD C = 同参数去掉语法约束（原 preds_c_l4）
#   Spider C/D/E = supp_queue.sh 的 sp_c / sp_ir
# 唯一的变化是训练数据：$DATA/sft_l4_v7（与 sft_l4 样本、划分、提示逐条相同，只改了 IR 目标）。
# 每个种子：训练 → BIRD C/D/E → Spider C/D/E；单步失败只记录，不中断后续步骤。
# 评分两种口径都算：原口径与 --sqlite-dq（静态检查按 SQLite 双引号语义）。
source /root/autodl-tmp/env.sh
cd $PROJ
V=$OUT/v7; mkdir -p $V/dq
TRAIN=$DATA/sft_l4_v7/ir_train.jsonl; DEVIN=$DATA/sft_l4_v7/ir_devin.jsonl
BTB=$DATA/bird/dev_tables.json; BDB=$DATA/bird/dev_databases; BDV=$DATA/bird/dev.json
STB=$DATA/spider/tables.json; SDB=$DATA/spider/database; SDV=$DATA/spider/dev.json
GR_B=$PROJ/grammars/bird_dev_l4; GR_SP=$OUT/grammars_spider_l4
LOG=$V/queue.log

step() { echo "===== $1  $(date '+%F %T') =====" | tee -a $LOG; }
run()  { "$@" >> $LOG 2>&1 || echo "!!!!! FAILED: $*" | tee -a $LOG; }
EV()   { # $1=pred $2=name $3=db-root $4=tables
  run python eval_harness.py --pred $1 --db-root $3 --tables $4 \
    --static-check --name $2 --out $V/report_$2.json
  run python eval_harness.py --pred $1 --db-root $3 --tables $4 \
    --static-check --sqlite-dq --name $2 --out $V/dq/report_$2.json
}

train () {
  local s=$1
  step "TRAIN IR seed $s"
  run python train_lora.py --model $MODEL --data $TRAIN --eval $DEVIN \
    --seed $s --out $V/lora_ir_v7_s$s
  if [ ! -f $V/lora_ir_v7_s$s/adapter_model.safetensors ]; then
    echo "!!!!! seed $s 没有产出 adapter，跳过该种子的推理" | tee -a $LOG
    return 1
  fi
}

bird () {
  local s=$1; local L=$V/lora_ir_v7_s$1
  step "BIRD C seed $s"
  run python run_inference.py --model $MODEL --lora $L --data $BDV --tables $BTB \
    --dataset bird_dev --split devin --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --out $V/preds_irraw_s$s.jsonl
  EV $V/preds_irraw_s$s.jsonl C_irraw_v7_s$s $BDB $BTB
  step "BIRD D seed $s"
  run python run_inference.py --model $MODEL --lora $L --data $BDV --tables $BTB \
    --dataset bird_dev --split devin --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --grammar-dir $GR_B --grammar-level l4 --out $V/preds_irl4con_s$s.jsonl
  EV $V/preds_irl4con_s$s.jsonl D_irl4con_v7_s$s $BDB $BTB
  step "BIRD E seed $s"
  run python repair_loop.py --model $MODEL --lora $L --pred $V/preds_irl4con_s$s.jsonl \
    --fmt ir --db-root $BDB --tables $BTB --max-rounds 2 --check-empty \
    --grammar-dir $GR_B --grammar-level l4 \
    --backend hf --batch-size 8 --max-new 1536 --out $V/preds_irl4rep_s$s.jsonl
  EV $V/preds_irl4rep_s$s.jsonl E_irl4rep_v7_s$s $BDB $BTB
}

spider () {
  local s=$1; local L=$V/lora_ir_v7_s$1
  step "SPIDER C seed $s"
  run python run_inference.py --model $MODEL --lora $L --data $SDV --tables $STB \
    --dataset spider_dev --split devood --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --out $V/preds_sp_irraw_s$s.jsonl
  EV $V/preds_sp_irraw_s$s.jsonl SP_C_irraw_v7_s$s $SDB $STB
  step "SPIDER D seed $s"
  run python run_inference.py --model $MODEL --lora $L --data $SDV --tables $STB \
    --dataset spider_dev --split devood --fmt ir --backend hf --batch-size 8 --max-new 1536 \
    --grammar-dir $GR_SP --grammar-level l4 --out $V/preds_sp_irl4con_s$s.jsonl
  EV $V/preds_sp_irl4con_s$s.jsonl SP_D_irl4con_v7_s$s $SDB $STB
  step "SPIDER E seed $s"
  run python repair_loop.py --model $MODEL --lora $L --pred $V/preds_sp_irl4con_s$s.jsonl \
    --fmt ir --db-root $SDB --tables $STB --max-rounds 2 --check-empty \
    --grammar-dir $GR_SP --grammar-level l4 \
    --backend hf --batch-size 8 --max-new 1536 --out $V/preds_sp_irl4rep_s$s.jsonl
  EV $V/preds_sp_irl4rep_s$s.jsonl SP_E_irl4rep_v7_s$s $SDB $STB
}

step "QUEUE START"
for s in 42 1337 2024; do
  train $s && { bird $s; spider $s; touch $V/SEED_${s}_DONE; }
done
step "QUEUE DONE"
touch $V/QUEUE_DONE

# 安全网：队列结束 40 分钟后自动关机（停止计费）；存在 $V/NO_SHUTDOWN 则不关机
sleep 2400
[ -f $V/NO_SHUTDOWN ] || { echo "auto shutdown $(date)" >> $LOG; shutdown; }
