#!/bin/bash

export LD_PRELOAD=/share/mayanqi/libnccl.so.2.23.4
export NCCL_TOPO_FILE=/share/baidu-nccl/topo_a800_hpc_bcc.xml
export DISABLE_MLFLOW_INTEGRATION=TRUE

export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export NCCL_ALGO=^NVLS,NVLSTree
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
hostfile=/etc/mpi/hostfile

# export CUDA_VISIBLE_DEVICES=4,5,6,7

# Fine-tuning
num_nodes=1
node_rank=0
master_addr='localhost'
master_port=29501
model_path='/ytech_m2v5_hdd/workspace/kling_mm/Models/BAGEL-7B-MoT'
EXP_NAME=0721_test_save
GPU_NUM=8
torchrun \
  --nnodes=$num_nodes \
  --node_rank=$node_rank \
  --nproc_per_node=$GPU_NUM \
  --master_addr=$master_addr \
  --master_port=$master_port \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/multiip.yaml \
  --model_path $model_path \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume-from Bagel/ckpts/0721_test_save/0000005 \
  --finetune_from_hf True \
  --auto_resume False \
  --resume-model-only False \
  --finetune-from-ema False \
  --log_every 1 \
  --lr 2e-5 \
  --num_worker 1 \
  --num_shard $GPU_NUM \
  --wandb_name "${EXP_NAME}" \
  --results_dir "./results/${EXP_NAME}" \
  --checkpoint_dir "./ckpts/${EXP_NAME}" \
  --cpu_offload False \
  --save_every 5 \
  --expected_num_tokens 8192 \
  --max_num_tokens 9472 \
  --max_num_tokens_per_sample 8192
  # --expected_num_tokens 10240 \
  # --max_num_tokens 11520 \
  # --max_num_tokens_per_sample 10240 \