import json
import os
import random
from typing import Dict, List, Union
from PIL import Image

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from .transforms import ImageTransform
from torch.nn.utils.rnn import pad_sequence
from .data_utils import (
    get_flattened_position_ids_interpolate,
    get_flattened_position_ids_extrapolate, 
    len2weight,
    patchify, 
    prepare_attention_mask_per_sample, 
)
from einops import rearrange
import numpy as np

def concat_gen_sample(sample, image_downsample=16, max_latent_size=64):
    # 模拟 special token id
    bos_token_id = 101  # [CLS] for BERT
    eos_token_id = 102  # [SEP] for BERT
    start_of_image = 200000  # 自定义图像起始 token
    end_of_image = 200001    # 自定义图像结束 token


    sample_concated = {
        "sample_lens": [],
        "position_ids": [],
        "split_lens": [],
        "attn_modes": [],
        # text
        "text_ids": [],
        "text_indexes": [],
        
        # condition image
        "vae_condition_image_tensors": [],
        "latent_condition_position_ids": [],
        "vae_condition_token_indexes": [],

        # target image
        "vae_image_tensors": [],
        "latent_position_ids": [],
        "vae_token_indexes": [],
        "vae_latent_shapes": [],
        "timesteps": [],
    }

    curr = 0
    curr_rope_id = 0

    # text
    text_ids = [bos_token_id] + sample["prompt_ids"].tolist()  + [eos_token_id]
    sample_concated["text_ids"] = text_ids
    sample_concated["text_indexes"] = range(curr, curr + len(text_ids))
    ["position_ids"] = range(curr_rope_id, curr_rope_id + len(text_ids))
    curr += len(text_ids)
    curr_rope_id += len(text_ids)
    sample_concated["split_lens"].append(len(text_ids))
    sample_concated["attn_modes"].append("causal")

    # condition image
    curr_split_len = 0
    for img in sample["condition_images"]:
        # special token: <|startofimage|>
        sample_concated["text_ids"].append(start_of_image)
        sample_concated["text_indexes"].append(curr)
        curr += 1

        # preprocess image
        sample_concated["vae_condition_image_tensors"].append(img)
        h, w = img.shape[1] // image_downsample, img.shape[2] // image_downsample
        sample_concated['vae_latent_shapes'].append((h, w))
        num_img_tokens = h * w

        sample_concated["latent_condition_position_ids"].append(
            get_flattened_position_ids_extrapolate(
            img.shape[1], img.shape[2], image_downsample, max_latent_size
        ))
        sample_concated["vae_condition_token_indexes"].extend(range(curr, curr + num_img_tokens))

        curr += num_img_tokens

        # special token: <|endofimage|>
        sample_concated["text_ids"].append(end_of_image)
        sample_concated["text_indexes"].append(curr)
        curr += 1

        # position
        sample_concated["position_ids"].extend([curr_rope_id] * (num_img_tokens + 2))
        curr_rope_id += 1

        # split_lens
        curr_split_len = curr_split_len + num_img_tokens + 2

    # attention
    sample_concated["attn_modes"].append("full")
    # split_lens
    sample_concated["split_lens"].append(curr_split_len)


    # target image
    # special token: <|startofimage|>
    sample_concated["text_ids"].append(start_of_image)
    sample_concated["text_indexes"].append(curr)
    curr += 1

    # preprocess image
    target_img = sample["target_image"]
    sample_concated["vae_image_tensors"].append(target_img)
    h, w = target_img.shape[1] // image_downsample, target_img.shape[2] // image_downsample
    sample_concated['vae_latent_shapes'].append((h, w))
    num_img_tokens = h * w

    sample_concated["latent_position_ids"].append(
        get_flattened_position_ids_extrapolate(
        target_img.shape[1], target_img.shape[2], image_downsample, max_latent_size
    ))

    sample_concated["vae_token_indexes"].extend(range(curr, curr + num_img_tokens))
    curr += num_img_tokens

    # special token: <|endofimage|>
    sample_concated["text_ids"].append(end_of_image)
    sample_concated["text_indexes"].append(curr)
    curr += 1

    # timestep
    timestep = np.random.randn()
    sample_concated["timesteps"].extend([timestep] * num_img_tokens)

    # position
    sample_concated["position_ids"].extend([curr_rope_id] * (num_img_tokens + 2))
    curr_rope_id += 1

    # attention
    sample_concated["attn_modes"].append("noise")
    # split_lens
    sample_concated["split_lens"].append(num_img_tokens + 2)


    # sample_lens
    sample_concated["sample_lens"] = curr

    return sample_concated

