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

class MultimodalDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        jsonl_path: str = "/m2v_intern/wangyuran/dataset/flux/grounding_filtered_reformatted.jsonl",
        image_root: str = "/m2v_intern/wangyuran/dataset/flux/flux_gen_image_filter",
        max_text_length: int = 64,
        task_type: str = "both"
    ):
        self.samples = []
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length
        self.task_type = task_type

        self.transform = ImageTransform(image_stride=16, max_image_size=1024, min_image_size=512)
        self.vit_transform = ImageTransform(image_stride=14, max_image_size=1024, min_image_size=512)

        with open(jsonl_path, "r") as f:
            for line in f:
                data = json.loads(line)
                task = "gen" # 暂时写死
                if self.task_type in ["both", task]:
                    self.samples.append((task, data))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        '''
        data = {
            "sample_id": "sample_0", 
            "condition": {
                "condition_0": {"name": "woman", "coordinates": [490, 105, 867, 963]}, 
                "condition_1": {"name": "wolf", "coordinates": [119, 539, 414, 963]}
            }, 
            "description": ""
        }

        '''
        task, data = self.samples[idx]
        prompt = data.get("description", "")
        prompt_ids = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt"
        ).input_ids[0]

        if task == "gen":
            condition_imgs = []
            cond_prompts = []

            for cond_id, cond in data["condition"].items():
                img_path = os.path.join(self.image_root, data["sample_id"], f"{cond_id}_fused.png")
                image = Image.open(img_path).convert("RGB")
                image_tensor = self.transform(image)
                condition_imgs.append(image_tensor)

                # 条件prompt → token
                cond_prompt = self.tokenizer(
                    cond["name"],
                    padding="max_length",
                    truncation=True,
                    max_length=5,
                    return_tensors="pt"
                ).input_ids[0]
                cond_prompts.append(cond_prompt)

            target_path = os.path.join(self.image_root, data["sample_id"], "target.png")
            target_img = self.transform(Image.open(target_path).convert("RGB"))

            return {
                "task": "gen",
                "prompt_ids": prompt_ids,
                "condition_images": torch.stack(condition_imgs),
                "condition_prompts": torch.stack(cond_prompts),
                "target_image": target_img
            }

        else:  # task == "und"
            return {}




def pack_gen_sample(sample, image_downsample=16, max_latent_size=64):
    """
    将一个 gen 类型样本转换为 packed 格式
    """
    # 模拟 special token id
    bos_token_id = 101  # [CLS] for BERT
    eos_token_id = 102  # [SEP] for BERT
    start_of_image = 200000  # 自定义图像起始 token
    end_of_image = 200001    # 自定义图像结束 token




    sequence_status = {
        "sample_lens": [],

        "packed_text_ids": [],
        "packed_text_indexes": [],
        "packed_position_ids": [],

        "vae_image_tensors": [],
        "packed_latent_position_ids": [],
        "packed_vae_token_indexes": [],
        "patchified_vae_latent_shapes": [],
        
        "packed_timesteps": [],
    }

    curr = 0
    curr_rope_id = 0
    total_len = 0

    # text
    prompt_ids = sample["prompt_ids"]
    prompt_ids = [bos_token_id] + prompt_ids.tolist() + [eos_token_id]
    sequence_status["packed_text_ids"].extend(prompt_ids)
    sequence_status["packed_text_indexes"].extend(range(curr, curr + len(prompt_ids)))
    sequence_status["packed_position_ids"].extend(range(curr_rope_id, curr_rope_id + len(prompt_ids)))
    curr += len(prompt_ids)
    curr_rope_id += len(prompt_ids)
    total_len += len(prompt_ids)

    # image token 拼接：每张条件图像
    for img in sample["condition_images"]:
        sequence_status["packed_text_ids"].append(start_of_image)
        sequence_status["packed_text_indexes"].append(curr)
        sequence_status["packed_position_ids"].append(curr_rope_id)
        curr += 1
        total_len += 1

        sequence_status["vae_image_tensors"].append(img)
        h, w = img.shape[1] // image_downsample, img.shape[2] // image_downsample
        sequence_status['patchified_vae_latent_shapes'].append((h, w))
        num_img_tokens = h * w

        position_ids = get_flattened_position_ids_extrapolate(
            img.shape[1], img.shape[2], image_downsample, max_latent_size
        )
        sequence_status["packed_latent_position_ids"].append(position_ids)
        sequence_status["packed_vae_token_indexes"].extend(range(curr, curr + num_img_tokens))

        curr += num_img_tokens
        total_len += num_img_tokens

        sequence_status["packed_text_ids"].append(end_of_image)
        sequence_status["packed_text_indexes"].append(curr)
        sequence_status["packed_position_ids"].append(curr_rope_id)
        curr += 1
        total_len += 1
        curr_rope_id += 1

    # target image
    target_img = sample["target_image"]
    sequence_status["vae_image_tensors"].append(target_img)
    h, w = target_img.shape[1] // image_downsample, target_img.shape[2] // image_downsample
    sequence_status['patchified_vae_latent_shapes'].append((h, w))
    num_img_tokens = h * w

    sequence_status["packed_text_ids"].append(start_of_image)
    sequence_status["packed_text_indexes"].append(curr)
    sequence_status["packed_position_ids"].append(curr_rope_id)
    curr += 1
    total_len += 1

    position_ids = get_flattened_position_ids_extrapolate(
        target_img.shape[1], target_img.shape[2], image_downsample, max_latent_size
    )
    sequence_status["packed_latent_position_ids"].append(position_ids)
    sequence_status["packed_vae_token_indexes"].extend(range(curr, curr + num_img_tokens))
    curr += num_img_tokens
    total_len += num_img_tokens

    sequence_status["packed_text_ids"].append(end_of_image)
    sequence_status["packed_text_indexes"].append(curr)
    sequence_status["packed_position_ids"].append(curr_rope_id)
    curr += 1
    total_len += 1
    sequence_status["sample_lens"].append(total_len)

    timestep = np.random.randn()
    sequence_status["packed_timesteps"].extend([timestep] * num_img_tokens)  # for latent tokens
    return sequence_status


def collate_gen_fn(batch):
    """
    batch: List[Dict] → 合并为 packed tensors
    """
    all_text_ids, all_text_indexes, all_pos_ids = [], [], []
    all_latent_pos_ids, all_token_indexes = [], []
    all_images, sample_lens = [], []
    all_patchified_vae_latent_shapes = []
    all_timesteps = []

    curr_offset = 0
    for sample in batch:
        packed = pack_gen_sample(sample)
        L = packed["sample_lens"][0]

        all_text_ids.extend(packed["packed_text_ids"])
        all_text_indexes.extend([i + curr_offset for i in packed["packed_text_indexes"]])
        all_pos_ids.extend(packed["packed_position_ids"])
        all_token_indexes.extend([i + curr_offset for i in packed["packed_vae_token_indexes"]])
        all_latent_pos_ids.append(packed["packed_latent_position_ids"][-1])
        all_images.append(packed["vae_image_tensors"][-1])
        all_patchified_vae_latent_shapes.append(packed["patchified_vae_latent_shapes"][-1])
        sample_lens.append(L)
        all_timesteps.extend(packed["packed_timesteps"])

        curr_offset += L

    return {
        "sequence_length": sum(sample_lens),

        "packed_text_ids": torch.tensor(all_text_ids, dtype=torch.long),
        "packed_text_indexes": torch.tensor(all_text_indexes, dtype=torch.long),
        "sample_lens": sample_lens,
        "packed_position_ids": torch.tensor(all_pos_ids, dtype=torch.long),

        "padded_images": torch.stack(all_images),  # target image only
        "patchified_vae_latent_shapes": all_patchified_vae_latent_shapes,
        "packed_latent_position_ids": torch.cat(all_latent_pos_ids, dim=0),
        "packed_vae_token_indexes": torch.tensor(all_token_indexes, dtype=torch.long),
        "packed_timesteps": torch.tensor(all_timesteps, dtype=torch.long),
    }