import os
import yaml
import torch
from torch.utils.data import DataLoader
from transformers import set_seed

from data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from data.data_utils import add_special_tokens
from modeling.qwen2 import Qwen2Tokenizer

from argparse import ArgumentParser
import matplotlib.pyplot as plt

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--dataset_config_file", type=str, default="data/configs/multiip_omnigen_multi.yaml", help="YAML config file for dataset.")
    parser.add_argument("--llm_path", type=str, default="/ytech_m2v5_hdd/workspace/kling_mm/Models/BAGEL-7B-MoT", help="Tokenizer path.")
    parser.add_argument("--num_samples", type=int, default=3, help="Number of batches to inspect.")
    return parser.parse_args()


def visualize_attention_mask(mask, title="Attention Mask", save_path=None):
    """
    mask: torch.Tensor of shape [L, L] or [1, L, L]
    """
    if mask.dim() == 3:
        mask = mask[0]
    mask_np = mask.cpu().numpy()
    plt.figure(figsize=(6, 6))
    plt.imshow(mask_np, cmap='gray', interpolation='nearest')
    plt.title(title)
    plt.xlabel("Key")
    plt.ylabel("Query")
    plt.colorbar()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def main():
    args = parse_args()

    # Step 1: Load dataset config
    with open(args.dataset_config_file, "r") as f:
        dataset_meta = yaml.safe_load(f)
    dataset_config = DataConfig(grouped_datasets=dataset_meta)
    dataset_config.vit_patch_size = 14
    dataset_config.max_num_patch_per_side = 70
    dataset_config.vae_image_downsample = 2 * 8
    dataset_config.max_latent_size = 64
    dataset_config.text_cond_dropout_prob = 0
    dataset_config.vae_cond_dropout_prob = 0
    dataset_config.vit_cond_dropout_prob = 0

    # Step 2: Setup tokenizer & special tokens
    tokenizer = Qwen2Tokenizer.from_pretrained(args.llm_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Step 3: Create PackedDataset
    train_dataset = PackedDataset(
        dataset_config,
        tokenizer=tokenizer,
        special_tokens=new_token_ids,
        local_rank=0,
        world_size=1,
        num_workers=0,
        expected_num_tokens=16384,
        max_num_tokens_per_sample=16384,
        max_num_tokens=16384,
        max_buffer_size=20,
        prefer_buffer_before=4096,
        interpolate_pos=False,
        use_flex=False,
        data_status=None
    )
    train_dataset.set_epoch(42)

    # Step 4: Wrap in DataLoader
    loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_wrapper(),
        pin_memory=True
    )

    # Step 5: Iterate and print
    for i, batch in enumerate(loader):
        print(f"\n=== Batch {i+1} ===")
        data_dict = batch.to_dict()
        for key, value in data_dict.items():
            if key == "vit_token_seqlens" or isinstance(value, int):
                print(f"{key}: {value}")
            elif key == "packed_latent_position_ids":
                print(f"{key}: {value.shape}")
                # print(f"{key}: {value.tolist()}")
            elif key == "packed_timesteps":
                print(f"{key}: {value.shape}")
                # print(f"{key}: {value.tolist()}")
            elif key == "nested_attention_masks":
                print(f"{key}: {value[0].shape}")
                # visualize_attention_mask(value[0], title=f"Nested Attention Mask #{i}", save_path=f"attn_mask_batch{i}.png")
            elif isinstance(value, torch.Tensor):
                print(f"{key}: {value.shape}, dtype={value.dtype}")
            elif isinstance(value, list):
                print(f"{key}: {value}, len={len(value)}")
            else:
                print(f"{key}: {type(value)}")
        if i + 1 >= args.num_samples:
            break

if __name__ == "__main__":
    torch.set_printoptions(threshold=1000, edgeitems=3)
    set_seed(42)
    main()

'''
source /pfs/wangzihao11/miniconda3/bin/activate bagel_wyr
cd /m2v_intern/wangyuran/Bagel
python test_data_fsdp.py
'''