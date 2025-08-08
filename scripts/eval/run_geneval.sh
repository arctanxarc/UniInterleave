# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

set -x
export CUDA_VISIBLE_DEVICES=7
GPUS=1
PORT=12346

# model_path=/m2v_intern/wangyuran/Bagel/ckpts/0722_omnigen50000_imgtoken_wovit/0000500
# output_path=/m2v_intern/wangyuran/Bagel/eval/gen/geneval/results/0722_omnigen50000_imgtoken_wovit_0000500
model_path=/m2v_intern/wangyuran/Bagel/CHECKPOINT/BAGEL-7B-MoT
output_path=/m2v_intern/wangyuran/Bagel/eval/gen/geneval/results/BAGEL-7B-MoT

# generate images
torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node=$GPUS \
    --master_addr=127.0.0.1 \
    --master_port=$PORT \
    ./eval/gen/gen_images_mp.py \
    --output_dir $output_path/images \
    --metadata_file /m2v_intern/wangyuran/Bagel/eval/gen/geneval/prompts/evaluation_metadata.jsonl \
    --batch_size 1 \
    --num_images 4 \
    --resolution 1024 \
    --max_latent_size 64 \
    --model-path $model_path


# calculate score
torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node=$GPUS \
    --master_addr=127.0.0.1 \
    --master_port=$PORT \
    ./eval/gen/geneval/evaluation/evaluate_images_mp_0808.py \
    $output_path/images \
    --outfile $output_path/results.jsonl \
    --model-path ./eval/gen/geneval/model


# summarize score
python ./eval/gen/geneval/evaluation/summary_scores.py $output_path/results.jsonl