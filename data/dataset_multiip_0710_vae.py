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
from torch.utils.data import IterableDataset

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
        self.transform_cond = ImageTransform(image_stride=16, max_image_size=768, min_image_size=512)
        self.vit_transform = ImageTransform(image_stride=14, max_image_size=518, min_image_size=224)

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
                image = Image.open(img_path).convert("RGB") # (1024, 1024)
                # print(f"before transform: {image.size}")
                image_tensor = self.transform_cond(image)
                # print(f"after transform: {image_tensor.shape}") # [3, 770, 770]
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

            sample =  {
                "task": "gen",
                "prompt_ids": prompt_ids,
                "condition_images": torch.stack(condition_imgs),
                "condition_prompts": torch.stack(cond_prompts),
                "target_image": target_img
            }
            return sample

        else:  # task == "und"
            return {}


class PackedCollatorForGen:
    def __init__(self, tokenizer, 
    vae_image_downsample=16, max_latent_size=32, vit_patch_size=14, vit_max_num_patch_per_side=70, interpolate_pos=False):
        self.vae_image_downsample = vae_image_downsample
        self.max_latent_size = max_latent_size
        self.vit_patch_size = vit_patch_size
        self.vit_max_num_patch_per_side = vit_max_num_patch_per_side

        self.bos_token_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
        self.eos_token_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
        self.start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')

        self.interpolate_pos = interpolate_pos
        if self.interpolate_pos:
            self.get_flattened_position_ids = get_flattened_position_ids_interpolate
        else:
            self.get_flattened_position_ids = get_flattened_position_ids_extrapolate

    def __call__(self, batch):
        packed = {
            "sequence_length": 0,
            "sample_lens": [],
            "packed_position_ids": [],
            "attn_modes": [],
            "split_lens": [],
            # text
            "packed_text_ids": [],
            "packed_text_indexes": [],
            # condition image
            "packed_vit_tokens": [],
            "packed_vit_position_ids": [],
            "packed_vit_token_indexes": [],
            "vit_token_seqlens": [],
            # condition and target image
            "packed_vae_image_tensors": [],
            "packed_latent_position_ids": [],
            "packed_vae_token_indexes": [],
            "packed_vae_latent_shapes": [],
            "packed_timesteps": [],
            "mse_loss_indexes": []
        }

        curr_idx = 0
        curr_rope_id = 0

        for sample in batch:
            # ===== text =====
            text_ids = [self.bos_token_id] + sample["prompt_ids"].tolist() + [self.eos_token_id]
            packed["packed_text_ids"].extend(text_ids)
            packed["packed_text_indexes"].extend(range(curr_idx, curr_idx + len(text_ids)))
            packed["packed_position_ids"].extend(range(curr_rope_id, curr_rope_id + len(text_ids)))

            packed["split_lens"].append(len(text_ids))
            packed["attn_modes"].append("causal")
            curr_idx += len(text_ids)
            curr_rope_id += len(text_ids)

            # ===== condition image =====
            cond_split_len = 0
            for img in sample["condition_images"]:
                # special token: <|startofimage|>
                packed["packed_text_ids"].append(self.start_of_image)
                packed["packed_text_indexes"].append(curr_idx)
                curr_idx += 1

                # preprocess image (no mse loss)
                ##### vae version
                packed["packed_vae_image_tensors"].append(img)
                h, w = img.shape[1] // self.vae_image_downsample, img.shape[2] // self.vae_image_downsample
                packed["packed_vae_latent_shapes"].append((h, w))
                num_img_tokens = h * w

                packed["packed_latent_position_ids"].append(
                    self.get_flattened_position_ids(
                    img.shape[1], img.shape[2], self.vae_image_downsample, self.max_latent_size
                ))

                packed["packed_vae_token_indexes"].extend(range(curr_idx, curr_idx + num_img_tokens))
                curr_idx += num_img_tokens
                ##### vae version


                ##### vit #####
                # vit_tokens = patchify(img, self.vit_patch_size)
                # num_img_tokens = vit_tokens.shape[0]
                # # print(f"img.shape={img.shape}  num_img_tokens={num_img_tokens}")
                # packed['packed_vit_token_indexes'].extend(range(curr_idx, curr_idx + num_img_tokens))
                # curr_idx += num_img_tokens
                # packed['packed_vit_tokens'].append(vit_tokens)
                # packed['vit_token_seqlens'].append(num_img_tokens)
                # packed['packed_vit_position_ids'].append(
                #     self.get_flattened_position_ids(
                #         img.size(1), img.size(2),
                #         self.vit_patch_size, 
                #         max_num_patches_per_side=self.vit_max_num_patch_per_side
                #     )
                # )
                ##### vit #####

                # special token: <|endofimage|>
                packed["packed_text_ids"].append(self.end_of_image)
                packed["packed_text_indexes"].append(curr_idx)
                curr_idx += 1

                # timestep
                packed["packed_timesteps"].extend([float('-inf')] * num_img_tokens)

                # position
                packed["packed_position_ids"].extend([curr_rope_id] * (num_img_tokens + 2))
                curr_rope_id += 1

                # split_len
                cond_split_len = cond_split_len + 2 + num_img_tokens

            packed["split_lens"].append(cond_split_len)
            packed["attn_modes"].append("full")

            # ===== target image =====
            # special token: <|startofimage|>
            packed["packed_text_ids"].append(self.start_of_image)
            packed["packed_text_indexes"].append(curr_idx)
            curr_idx += 1

            # preprocess image & mse loss
            target_img = sample["target_image"]
            packed["packed_vae_image_tensors"].append(target_img)
            h, w = target_img.shape[1] // self.vae_image_downsample, target_img.shape[2] // self.vae_image_downsample
            packed["packed_vae_latent_shapes"].append((h, w))
            num_tokens = h * w

            packed["packed_latent_position_ids"].append(
                self.get_flattened_position_ids(
                target_img.shape[1], target_img.shape[2], self.vae_image_downsample, self.max_latent_size
            ))
            packed["packed_vae_token_indexes"].extend(range(curr_idx, curr_idx + num_tokens))
            packed['mse_loss_indexes'].extend(range(curr_idx, curr_idx + num_tokens))
            curr_idx += num_tokens

            # special token: <|endofimage|>
            packed["packed_text_ids"].append(self.end_of_image)
            packed["packed_text_indexes"].append(curr_idx)
            curr_idx += 1

            # timestep
            packed["packed_timesteps"].extend([np.random.randn()] * num_tokens)

            # position
            packed["packed_position_ids"].extend([curr_rope_id] * (num_tokens + 2))
            curr_rope_id += 1
            
            # attention & split_lens
            packed["split_lens"].append(num_tokens + 2)
            packed["attn_modes"].append("noise")

            packed["sample_lens"].append(len(text_ids) + cond_split_len + num_tokens + 2)

        packed["sequence_length"] = curr_idx
        assert packed["sequence_length"] == sum(packed["sample_lens"])
        return packed





class SequencePackingDataset(IterableDataset):
    def __init__(
        self,
        base_dataset: MultimodalDataset,
        collator: PackedCollatorForGen,
        expected_num_tokens: int = 24320,
        max_num_tokens: int = 24576,
        max_num_tokens_per_sample: int = 24320,
        seed: int = 42,
    ):
        self.base_dataset = base_dataset
        self.collator = collator
        self.expected_num_tokens = expected_num_tokens
        self.max_num_tokens = max_num_tokens
        self.max_num_tokens_per_sample = max_num_tokens_per_sample
        self.seed = seed

    def __iter__(self):
        # 每个 epoch 打乱样本索引
        rng = random.Random(self.seed + int(torch.utils.data.get_worker_info().seed) if torch.utils.data.get_worker_info() else self.seed)
        indices = list(range(len(self.base_dataset)))
        rng.shuffle(indices)

        curr_len = 0
        samples = []

        for i in indices:
            sample = self.base_dataset[i]
            
            # text token num
            sample_token_len = len(sample["prompt_ids"]) + 2
            # condition image token num
            sample_token_len = sample_token_len + sum([
                (img.shape[1] // 14) * (img.shape[2] // 14) + 2
                for img in sample["condition_images"]
            ])
            # tar
            sample_token_len = sample_token_len + (sample["target_image"].shape[1] // 16) * (sample["target_image"].shape[2] // 16) + 2
            sample_token_len += 2

            if sample_token_len > self.max_num_tokens_per_sample:
                print(f"skip a sample with length {sample_token_len}")
                continue
            if curr_len + sample_token_len > self.max_num_tokens:
                # pack 当前 batch 并 yield
                yield self.to_tensor(self.collator(samples))
                samples = [sample]
                curr_len = sample_token_len
            else:
                samples.append(sample)
                curr_len += sample_token_len

        if samples:
            yield self.to_tensor(self.collator(samples))

    def to_tensor(self, packed):
        data = dict(
            sequence_length=packed['sequence_length'],
            sample_lens=packed['sample_lens'],
            packed_position_ids=torch.tensor(packed['packed_position_ids']),
            # text
            packed_text_ids=torch.tensor(packed['packed_text_ids']),
            packed_text_indexes=torch.tensor(packed['packed_text_indexes']),
        )

        # sequence pad
        pad_len = self.max_num_tokens - data['sequence_length']
        data['split_lens'] = packed['split_lens'] + [pad_len]
        data['attn_modes'] = packed['attn_modes'] + ['causal']
        data['sample_lens'] += [pad_len]

        # condition image
        if len(packed['packed_vit_tokens']) > 0:
            data['packed_vit_tokens'] = torch.cat(packed['packed_vit_tokens'], dim=0)
            data['packed_vit_position_ids'] = torch.cat(packed['packed_vit_position_ids'], dim=0)
            data['packed_vit_token_indexes'] = torch.tensor(packed['packed_vit_token_indexes'])
            data['vit_token_seqlens'] = torch.tensor(packed['vit_token_seqlens'])
        
        # target image
        if len(packed["packed_vae_image_tensors"]) > 0:
            # target image pad
            image_tensors = packed["packed_vae_image_tensors"]
            image_sizes = [item.shape for item in image_tensors]
            max_image_size = [max(item) for item in list(zip(*image_sizes))]
            padded_images = torch.zeros(size=(len(image_tensors), *max_image_size))
            for i, image_tensor in enumerate(image_tensors):
                padded_images[i, :, :image_tensor.shape[1], :image_tensor.shape[2]] = image_tensor

            data['padded_images'] = padded_images
            data['patchified_vae_latent_shapes'] = packed['packed_vae_latent_shapes']
            data['packed_latent_position_ids'] = torch.cat(packed['packed_latent_position_ids'], dim=0)
            data['packed_vae_token_indexes'] = torch.tensor(packed['packed_vae_token_indexes'])

        # visual generation task
        if len(packed['packed_timesteps']) > 0:
            data['packed_timesteps'] = torch.tensor(packed['packed_timesteps'])
            data['mse_loss_indexes'] = torch.tensor(packed['mse_loss_indexes'])

        # TODO: Vit image & text generation task

        return data

