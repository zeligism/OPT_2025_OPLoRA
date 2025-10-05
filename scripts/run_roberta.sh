#!/bin/bash
# Runs RoBERTa on GLUE tasks.
# Try to change only optim, lora, and lr.

# Environment setup
export TOKENIZERS_PARALLELISM=false
# export CUDA_VISIBLE_DEVICES=3

# Experiment configuration
model=roberta
task=mnli    # mnli, mrpc, cola, rte, sts-b, etc.
optim=sgd  # sgd or adamw
lora=svdlora  # lora, oplora, svdlora, or full
num_train_epochs=3

# Optim
lr=2e-3  # sgd (1e-2 for lora, 2e-3 for full), adamw (5e-5 for lora, ...)
momentum=0.9
adam_beta1=0.9
adam_beta2=0.999
adam_epsilon=1e-8
weight_decay=0.0
max_grad_norm=1.0

# LoRA
lora_rank=8
oplora_iters=1
oplora_lmbd=1e-3

# Default command
cmd=(
  python src/run_glue.py \
    --model_name_or_path roberta-base \
    --task_name $task \
    --target_modules "query, value" \
    --do_train \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 128 \
    --max_seq_length 128 \
    --eval_steps 500 \
    --save_steps 500 \
    --logging_steps 10 \
    --num_train_epochs $num_train_epochs \
    --bf16 \
    --lr_scheduler_type "linear" \
    --warmup_ratio 0.00 \
    --eval_strategy steps \
    --save_strategy steps \
    --report_to tensorboard \
    --overwrite_output_dir \
    --ignore_mismatched_sizes \
    --save_total_limit 1
)

# ================ OPTIM ================
if [[ $optim == "sgd" ]]; then
  cmd+=(
    --optim sgd \
    --learning_rate $lr \
    --momentum $momentum \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="sgd(lr=${lr}_momentum=${momentum}_wd=${weight_decay}_clip=${max_grad_norm})"

elif [[ $optim == "adamw" ]]; then
  cmd+=(
    --optim adamw_torch \
    --learning_rate $lr \
    --adam_beta1 $adam_beta1 \
    --adam_beta2 $adam_beta2 \
    --adam_epsilon $adam_epsilon \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="adamw(lr=${lr}_betas=${adam_beta1},${adam_beta2}_eps=${adam_epsilon}_wd=${weight_decay}_clip=${max_grad_norm})"
fi

# ================ LORA ================
if [[ $lora == "lora" ]]; then
  cmd+=(
    --use_lora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="lora(rank=${lora_rank})"

elif [[ $lora == "svdlora" ]]; then
  cmd+=(
    --use_lora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --use_svdlora
  )
  lora_id="svdlora(rank=${lora_rank})"

elif [[ $lora == "oplora" ]]; then
  cmd+=(
    --use_lora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --use_oplora \
    --oplora_lookahead_iters $oplora_iters \
    --oplora_lmbd $oplora_lmbd
  )
  lora_id="oplora(rank=${lora_rank}_iters=${oplora_iters}_lmbd=${oplora_lmbd})"

else
  lora_id=full
fi

# Create output dir and add output dir args
exp_name="${model}_${task}_${optim}_${lora}"
method_id="${optim_id}_${lora_id}"
output_dir="output/${exp_name}/${method_id}"
cmd+=(--output_dir "${output_dir}" --logging_dir "${output_dir}/logs/")

# Execute command
echo ""
echo "Running: $output_dir"
echo "+ ${cmd[@]}"
"${cmd[@]}"