# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

export LD_PRELOAD=/share/mayanqi/libnccl.so.2.23.4
export NCCL_TOPO_FILE=/share/baidu-nccl/topo_a800_hpc_bcc.xml
export DISABLE_MLFLOW_INTEGRATION=TRUE

export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export NCCL_ALGO=^NVLS,NVLSTree
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
hostfile=/etc/mpi/hostfile

set -x
export CUDA_VISIBLE_DEVICES=0,2,3,4,5
GPUS=5
model_path=/m2v_intern/wangyuran/Bagel/ckpts/0801_omnigenmulti50000_imgtoken_wovit/0005000
cfg_img_scale=2.0
output_path=/m2v_intern/wangyuran/Bagel/eval/icg/dreambench/results/multiip/0801_omnigenmulti50000_imgtoken_wovit_0005000_${cfg_img_scale}

# generate images
torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node=$GPUS \
    --master_addr=127.0.0.1 \
    --master_port=12345 \
    ./eval/icg/gen_images_mp_dreambench_new.py \
    --output_dir $output_path/images \
    --metadata_file /m2v_intern/wangyuran/Bagel/eval/icg/dreambench/datasets/dreambench_multiip.json \
    --image_dir /m2v_intern/wangyuran/Bagel/eval/icg/dreambench/datasets \
    --num_images 6 \
    --resolution 1024 \
    --max_latent_size 64 \
    --model-path $model_path \
    --cfg_img_scale $cfg_img_scale