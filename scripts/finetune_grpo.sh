#!/bin/bash
# Reward functions	src/train/reward_funcs.py	Add any function that ends with _reward. The training script picks them up automatically.
# MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"
# MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"
# MODEL_NAME="Qwen/Qwen3-VL-8B-Instruct"
# TODO@wsg [x] test the grpo for 4b [] reward_funcs & training phase
MODEL_NAME="Qwen/Qwen3-VL-4B-Instruct"

export PYTHONPATH=src:$PYTHONPATH
# TODO@wsg: construct grpo dataset
CUDA_VISIBLE_DEVICES=2,3,6,7 deepspeed src/train/train_grpo.py \
    --deepspeed scripts/zero3.json \
    --model_id $MODEL_NAME \
    --data_path /home/sgwang/Dy_VL/fine_tune/oia_train.json\
    --image_folder /home/sgwang/Dy_VL/\
    --freeze_vision_tower False \
    --freeze_llm True \
    --freeze_merger False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir output/test_grpo \
    --num_train_epochs 1 \
    --num_generations 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --max_completion_length 256 \
    --max_prompt_length 512 \
    --image_min_pixels $((256 * 28 * 28)) \
    --image_max_pixels $((512 * 28 * 28)) \
    --learning_rate 5e-6 \
    --remove_unused_columns False \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to tensorboard \
    --lazy_preprocess True \
    --save_strategy "epoch" \
    --save_total_limit 10 \
    --dataloader_num_workers 4