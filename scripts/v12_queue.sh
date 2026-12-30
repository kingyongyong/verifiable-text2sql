#!/bin/bash
# v12 队列：G 组(SQL + 语法约束 + 修复) BIRD/Spider×3 种子；B 组按 SQLite 双引号语义诊断重跑。
source /root/autodl-tmp/env.sh; cd $PROJ
W=$OUT/weights; S=$OUT/supp; V=$OUT/v12; O=/root/autodl-tmp/orig; mkdir -p $V/dq
BTB=$DATA/bird/dev_tables.json; BDB=$DATA/bird/dev_databases
STB=$DATA/spider/tables.json; SDB=$DATA/spider/database
LOG=$V/queue.log
step() { echo "===== $1  $(date '+%F %T') =====" | tee -a $LOG; }
run()  { "$@" >> $LOG 2>&1 || echo "!!!!! FAILED: $*" | tee -a $LOG; }
EV()   { run python eval_harness.py --pred $1 --db-root $3 --tables $4 --static-check --sqlite-dq --name $2 --out $V/dq/report_$2.json; }
REP()  { # seed pred out db tb extra...
  local s=$1 p=$2 o=$3 db=$4 tb=$5; shift 5
  run python repair_loop.py --model $MODEL --lora $W/lora_sql_s$s --pred $p --fmt sql --db-root $db --tables $tb \
    --max-rounds 2 --check-empty --backend hf --batch-size 8 --max-new 512 --out $o "$@"; }
spA() { [ $1 = 42 ] && echo $O/preds_sp_sqlsft.jsonl || echo $S/preds_sp_sqlsft_s$1.jsonl; }
step "QUEUE START"
step "REPRO Spider B s42 (旧诊断)"
REP 42 $(spA 42) $V/repro_sp_sqlrep_s42.jsonl $SDB $STB
for s in 42 1337 2024; do
  step "SPIDER G s$s"
  REP $s $S/preds_sp_sqlcon_s$s.jsonl $V/preds_sp_sqlconrep_s$s.jsonl $SDB $STB --sqlite-dq --grammar-dir $OUT/grammars_sql_spider_v2 --grammar-level sql
  EV $V/preds_sp_sqlconrep_s$s.jsonl SP_G_sqlconrep_s$s $SDB $STB
  step "SPIDER B s$s (新诊断)"
  REP $s $(spA $s) $V/preds_sp_sqlrep_s$s.jsonl $SDB $STB --sqlite-dq
  EV $V/preds_sp_sqlrep_s$s.jsonl SP_B_sqlrep_s$s $SDB $STB
  step "BIRD G s$s"
  REP $s $S/preds_sqlcon_s$s.jsonl $V/preds_sqlconrep_s$s.jsonl $BDB $BTB --sqlite-dq --grammar-dir $OUT/grammars_sql_bird_v2 --grammar-level sql
  EV $V/preds_sqlconrep_s$s.jsonl G_sqlconrep_s$s $BDB $BTB
done
step "QUEUE DONE"; touch $V/QUEUE_DONE
sleep 2400
[ -f $V/NO_SHUTDOWN ] || { echo "auto shutdown $(date)" >> $LOG; shutdown; }
