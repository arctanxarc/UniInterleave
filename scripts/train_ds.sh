export LD_PRELOAD=/share/mayanqi/libnccl.so.2.23.4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_PORT=29527

EXP_NAME=xxx
GPU_NUM=4

# 从原bagel续训
deepspeed \
  --num_gpus $GPU_NUM \
  train/pretrain_unified_navit_ds.py \
  --model_path /ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume-from /ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT/ema.safetensors \
  --resume-model-only True \
  --log_every 10 \
  --save_every 500 \
  --total_steps 10000 \
  --visual_und True \
  --max_num_tokens 9728 \
  --max_num_tokens_per_sample 9728 \
  --deepspeed_config "ds_config_gpu_${GPU_NUM}.json" \
  --wandb_name "${EXP_NAME}" \
  --results_dir "./results/${EXP_NAME}" \
  --checkpoint_dir "./ckpts/${EXP_NAME}"\
  --dataset_name omnigen2