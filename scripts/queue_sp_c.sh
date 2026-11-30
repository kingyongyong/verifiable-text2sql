set -e
cd $PROJ
echo "=== SPIDER C: IR unconstrained ==="
python run_inference.py --model $MODEL --lora $OUT/lora_ir_l4 \
  --data $DATA/spider/dev.json --tables $DATA/spider/tables.json \
  --dataset spider_dev --split devood \
  --fmt ir --backend hf --batch-size 8 --max-new 1536 \
  --out $OUT/preds_sp_irraw.jsonl
python eval_harness.py --pred $OUT/preds_sp_irraw.jsonl \
  --db-root $DATA/spider/database --tables $DATA/spider/tables.json \
  --static-check --name SP_C_irraw --out $OUT/report_SP_C_irraw.json
echo "=== DONE ==="
