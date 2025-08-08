import torch
from torch.utils.data import DataLoader
from modeling.qwen2 import Qwen2Tokenizer
from data.dataset_multiip import MultimodalDataset, Omnigen2Dataset, PackedCollatorForGen, SequencePackingDataset
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def test_dataloader():
    print("load tokenizer")
    tokenizer = Qwen2Tokenizer.from_pretrained("/pfs/Models/Qwen2_5_1B5_Instruct")

    # raw_dataset = MultimodalDataset(
    #     tokenizer=tokenizer, 
    #     jsonl_path="/m2v_intern/wangyuran/dataset/flux/grounding_filtered_reformatted.jsonl", 
    #     image_root="/m2v_intern/wangyuran/dataset/flux/flux_gen_image_filter"
    # )
    raw_dataset = Omnigen2Dataset(
        tokenizer=tokenizer, 
        jsonl_path="/m2v_intern/wangyuran/Bagel/data/data_preprocess/omnigen2/video_icgen_multi.jsonl", 
        image_root="/m2v_intern/wangyuran/Dataset/X2I2/images/video_icgen/images"
    )
    collator = PackedCollatorForGen(tokenizer=tokenizer)
    packed_dataset = SequencePackingDataset(
        base_dataset=raw_dataset, 
        collator=collator,
        max_num_tokens_per_sample=13490,
        max_num_tokens=13490
    )
    dataloader = torch.utils.data.DataLoader(
        packed_dataset,
        batch_size=None,
        shuffle=False
    )

    # 测试一个 batch
    for batch_idx, batch in enumerate(dataloader):
        print(f"\n--- Batch {batch_idx} ---")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                if key in ["packed_latent_position_ids", "packed_vit_position_ids", "packed_position_ids"]:
                    print(f"{key}: tensor shape = {tuple(value.shape)}, value = {value.tolist()}")
                else:
                    print(f"{key}: tensor shape = {tuple(value.shape)}, value = {value}")
            else:
                print(f"{key}: value = {value if isinstance(value, list) else value}")

        if batch_idx == 0:  # 只测一个 batch
            break

if __name__ == "__main__":
    test_dataloader()
