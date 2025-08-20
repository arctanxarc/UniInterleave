export LD_PRELOAD=/share/mayanqi/libnccl.so.2.23.4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_PORT=29527

deepspeed \
  --num_gpus 4 \
  train/pretrain_unified_navit_ds.py \
  --model_path /ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume-from /m2v_intern/wangyuran/Bagel/CHECKPOINT/BAGEL-7B-MoT/ema.safetensors \
  --resume-model-only True \
  --log_every 10 \
  --save_every 500 \
  --deepspeed_config ds_config_gpu_4.json \
  --results_dir ./results/0710_vit \
  --checkpoint_dir ./ckpts/0710_vit \
  --total_steps 10000 \
  --visual_und True \
  --max_num_tokens 8960 \
  --max_num_tokens_per_sample 8960 \
  --wandb_name 0711_vit

# 12160 oom