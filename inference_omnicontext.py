import os
import time
import json
import torch
import datasets
import argparse
import random
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from accelerate import Accelerator

from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from data.transforms import ImageTransform
from data.data_utils import add_special_tokens, pil_img2rgb
from inferencer import InterleaveInferencer
from safetensors.torch import safe_open
from accelerate import load_checkpoint_and_dispatch, infer_auto_device_map, init_empty_weights


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--result_dir", type=str, default="results")
    parser.add_argument("--method_name", type=str, default="Bagel")

    parser.add_argument("--num_timesteps", type=int, default=50)
    parser.add_argument("--cfg_text_scale", type=float, default=4.0)
    parser.add_argument("--cfg_img_scale", type=float, default=1.0)
    parser.add_argument("--cfg_interval", type=float, nargs=2, default=[0.4, 1.0])
    parser.add_argument("--timestep_shift", type=float, default=3.0)
    parser.add_argument("--cfg_renorm_min", type=float, default=0.0)
    parser.add_argument("--cfg_renorm_type", type=str, default="global")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    return parser.parse_args()


def load_bagel_model(args, dtype):
    # Load configs
    llm_config = Qwen2Config.from_json_file(os.path.join(args.model_path, "llm_config.json"))
    vit_config = SiglipVisionConfig.from_json_file(os.path.join(args.model_path, "vit_config.json"))
    vae_model, vae_config = load_ae(local_path=os.path.join(args.model_path, "ae.safetensors"))

    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1

    bagel_config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, bagel_config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Device map & load checkpoint
    device_map = infer_auto_device_map(model, no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"])
    ckpt_file = "ema.safetensors" if "BAGEL-7B-MoT" in args.checkpoint_path else "model.safetensors"
    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(args.checkpoint_path, ckpt_file),
        device_map=device_map,
        offload_buffers=True,
        dtype=getattr(torch, dtype),
        offload_folder="/tmp/offload"
    )

    model.eval()

    inferencer = InterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=ImageTransform(1024, 512, 16),
        vit_transform=ImageTransform(image_stride=14, max_image_size=518, min_image_size=224),
        new_token_ids=new_token_ids
    )
    return inferencer


def preprocess_images(image_list):
    return [ImageOps.exif_transpose(pil_img2rgb(img)) for img in image_list]


def main():
    args = parse_args()
    accelerator = Accelerator(mixed_precision=args.dtype if args.dtype != "fp32" else "no")

    inferencer = load_bagel_model(args, args.dtype)

    # Load dataset
    test_dataset = datasets.load_dataset(args.test_data, split="train")
    loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=lambda x: x)
    loader = accelerator.prepare(loader)

    save_root = os.path.join(args.result_dir, args.method_name, "fullset")

    inference_hyper = dict(
        cfg_text_scale=args.cfg_text_scale,
        cfg_img_scale=args.cfg_img_scale,
        cfg_interval=args.cfg_interval,
        timestep_shift=args.timestep_shift,
        num_timesteps=args.num_timesteps,
        cfg_renorm_min=args.cfg_renorm_min,
        cfg_renorm_type=args.cfg_renorm_type,
        think=False
    )

    for batch in tqdm(loader, desc="Generating images...", disable=not accelerator.is_main_process):
        for sample in batch:
            key = sample["key"]
            task_type = sample["task_type"]
            instruction = sample["instruction"]
            input_images = preprocess_images(sample["input_images"])

            output_dict = inferencer.interleave_inference(input_lists=input_images + [instruction], **inference_hyper)

            save_dir = os.path.join(save_root, task_type)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{key}.png")

            if not os.path.exists(save_path):
                output_dict[0].save(save_path)


if __name__ == "__main__":
    main()



'''
accelerate launch --num_processes=8 run_bagel_inference.py \
--model_path "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT" \
--checkpoint_path "/m2v_intern/wangyuran/Bagel/ckpts/0724_omnigen50000_imgtoken_wovit_llmhalf/0001000" \
--test_data "OmniGen2/OmniContext" \
--result_dir "results" \
--method_name "Bagel" \
--num_timesteps 50 \
--cfg_text_scale 4.0 \
--cfg_img_scale 1.0

'''