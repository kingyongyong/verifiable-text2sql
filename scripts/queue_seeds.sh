set -e
cd $PROJ
df -h /root/autodl-tmp | tail -1
for S in 42 1337 2024; do
  echo "########## SQL seed $S  $(date) ##########"
  python train_lora.py --model $MODEL \
    --data $DATA/sft_l4/sql_train.jsonl --eval $DATA/sft_l4/sql_devin.jsonl \
    --seed $S --out $OUT/lora_sql_l4_s$S
done
for S in 1337 2024; do
  echo "########## IR  seed $S  $(date) ##########"
  python train_lora.py --model $MODEL \
    --data $DATA/sft_l4/ir_train.jsonl --eval $DATA/sft_l4/ir_devin.jsonl \
    --seed $S --out $OUT/lora_ir_l4_s$S
done
echo "########## ALL DONE $(date) ##########"
