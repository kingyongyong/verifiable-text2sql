set -e
cd $PROJ
M=$MODEL; TB=$DATA/spider/tables.json; DB=$DATA/spider/database
DV=$DATA/spider/dev.json; GR=$OUT/grammars_spider_l4

python make_grammar.py --ir-schema $PROJ/ir_schema.json --tables $TB \
  --all --level 3 --l4 --out $GR --validate $PROJ/cov_spider_dev_l4.json

E () { python eval_harness.py --pred $1 --db-root $DB --tables $TB \
       --static-check --name $2 --out $OUT/report_$2.json; }

echo "===== SPIDER B  $(date) ====="
python run_inference.py --model $M --lora $OUT/lora_sql_l4_s42 \
  --data $DV --tables $TB --dataset spider_dev --split devood \
  --fmt sql --backend hf --batch-size 8 --max-new 512 \
  --out $OUT/preds_sp_sqlsft.jsonl
E $OUT/preds_sp_sqlsft.jsonl SP_A_sqlsft
python repair_loop.py --model $M --lora $OUT/lora_sql_l4_s42 \
  --pred $OUT/preds_sp_sqlsft.jsonl --fmt sql --db-root $DB --tables $TB \
  --max-rounds 2 --check-empty --backend hf --batch-size 8 --max-new 512 \
  --out $OUT/preds_sp_sqlrep.jsonl
E $OUT/preds_sp_sqlrep.jsonl SP_B_sqlrep

echo "===== SPIDER E  $(date) ====="
python run_inference.py --model $M --lora $OUT/lora_ir_l4 \
  --data $DV --tables $TB --dataset spider_dev --split devood \
  --fmt ir --backend hf --batch-size 8 --max-new 1536 \
  --grammar-dir $GR --grammar-level l4 --out $OUT/preds_sp_irl4con.jsonl
E $OUT/preds_sp_irl4con.jsonl SP_D_irl4con
python repair_loop.py --model $M --lora $OUT/lora_ir_l4 \
  --pred $OUT/preds_sp_irl4con.jsonl --fmt ir --db-root $DB --tables $TB \
  --max-rounds 2 --check-empty --grammar-dir $GR --grammar-level l4 \
  --backend hf --batch-size 8 --max-new 1536 --out $OUT/preds_sp_irl4rep.jsonl
E $OUT/preds_sp_irl4rep.jsonl SP_E_irl4rep

echo "########## SPIDER DONE $(date) ##########"
