#!/bin/bash
seeds=(1 2 3 4 5 6 7 8 9 10)
for seed in ${seeds[@]}; do
    python finetune_for_rose-z.py --no_epochs 50 --base_model_type FacebookAI/xlm-roberta-base --batch_size 64 --batch_size_eval 512 --repeat 10 --data_load_dir $1 --data_test_dir $2 --results_dir $3 --orig_data_csv $4 --seed=$seed --repeat 10
done