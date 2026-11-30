set -e
cd $PROJ
M=$MODEL; TB=$DATA/bird/dev_tables.json; DB=$DATA/bird/dev_databases
DV=$DATA/bird/dev.json; GR=$OUT/grammars_l4

E () { python eval_harness.py --pred $1 --db-root $DB --tables $TB \
       --static-check --name $2 --out $OUT/report_$2.json; }

run_b () {
  S=$1; L=$2
  echo "===== B seed $S  $(date) ====="
  python run_inference.py --model $M --lora $L --data $DV --tables $TB \
    --dataset bird_dev --split devin --fmt sql --backend hf \
    --batch-size 8 --max-new 512 --out $OUT/preds_sqlsft_s$S.jsonl
  E $OUT/preds_sqlsft_s$S.jsonl A_sqlsft_s$S
  python repair_loop.py --model $M --lora $L --pred $OUT/preds_sqlsft_s$S.jsonl \
    --fmt sql --db-root $DB --tables $TB --max-rounds 2 --check-empty \
    --backend hf --batch-size 8 --max-new 512 --out $OUT/preds_sqlrep_s$S.jsonl
  E $OUT/preds_sqlrep_s$S.jsonl B_sqlrep_s$S
}

run_d () {
  S=$1; L=$2
  echo "===== D-L4 seed $S  $(date) ====="
  python run_inference.py --model $M --lora $L --data $DV --tables $TB \
    --dataset bird_dev --split devin --fmt ir --backend hf \
    --batch-size 8 --max-new 1536 --grammar-dir $GR --grammar-level l4 \
    --out $OUT/preds_irl4con_s$S.jsonl
  E $OUT/preds_irl4con_s$S.jsonl D_irl4con_s$S
  python repair_loop.py --model $M --lora $L --pred $OUT/preds_irl4con_s$S.jsonl \
    --fmt ir --db-root $DB --tables $TB --max-rounds 2 --check-empty \
    --grammar-dir $GR --grammar-level l4 \
    --backend hf --batch-size 8 --max-new 1536 --out $OUT/preds_irl4rep_s$S.jsonl
  E $OUT/preds_irl4rep_s$S.jsonl E_irl4rep_s$S
}

run_b 42 $OUT/lora_sql_l4_s42;     run_d 42 $OUT/lora_ir_l4
run_b 1337 $OUT/lora_sql_l4_s1337; run_d 1337 $OUT/lora_ir_l4_s1337
run_b 2024 $OUT/lora_sql_l4_s2024; run_d 2024 $OUT/lora_ir_l4_s2024
echo "########## INFER QUEUE DONE $(date) ##########"
