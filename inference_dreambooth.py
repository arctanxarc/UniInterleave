import os
import time
import json
import torch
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
    parser.add_argument("--eval_json_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="output/inference")

    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--num_timesteps", type=int, default=50)
    parser.add_argument("--cfg_text_scale", type=float, default=4.0)
    parser.add_argument("--cfg_img_scale", type=float, default=1.0)
    parser.add_argument("--cfg_interval", type=float, nargs=2, default=[0.4, 1.0])
    parser.add_argument("--timestep_shift", type=float, default=3.0)
    parser.add_argument("--cfg_renorm_min", type=float, default=0.0)
    parser.add_argument("--cfg_renorm_type", type=str, default="global")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_bagel_model(args, dtype):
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

    device_map = infer_auto_device_map(model, no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"])
    ckpt_file = "ema.safetensors" if "BAGEL-7B-MoT" in args.checkpoint_path else "model.safetensors"
    if dtype == "bf16":
        dtype = torch.bfloat16
    elif dtype == "fp16":
        dtype = torch.float16
    elif dtype == "fp32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(args.checkpoint_path, ckpt_file),
        device_map=device_map,
        offload_buffers=True,
        dtype=dtype,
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
    return [ImageOps.exif_transpose(pil_img2rgb(Image.open(img_path))) for img_path in image_list]


def main():
    args = parse_args()
    accelerator = Accelerator(mixed_precision=args.dtype if args.dtype != "fp32" else "no")

    inferencer = load_bagel_model(args, args.dtype)

    with open(args.eval_json_path, "rt") as f:
        data_dicts = json.load(f)
    data_root = os.path.dirname(args.eval_json_path)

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

    os.makedirs(args.save_path, exist_ok=True)

    for i, data_dict in enumerate(tqdm(data_dicts, desc="Generating images...", disable=not accelerator.is_main_process)):
        prompt = data_dict["prompt"]
        image_paths = [os.path.join(data_root, p) for p in data_dict["image_paths"]]

        for j in range(args.num_images_per_prompt):
            if (i * args.num_images_per_prompt + j) % accelerator.num_processes != accelerator.process_index:
                continue

            input_images = preprocess_images(image_paths)
            output_dict = inferencer.interleave_inference(input_lists=input_images + [prompt], **inference_hyper)

            output_path = os.path.join(args.save_path, f"{i}_{j}.png")
            output_dict[0].save(output_path)

            # 额外保存 json 文件记录信息
            save_info = {
                "prompt": prompt,
                "image_paths": data_dict["image_paths"]
            }
            with open(os.path.join(args.save_path, f"{i}_{j}.json"), "w") as f:
                json.dump(save_info, f, indent=2)


if __name__ == "__main__":
    main()

'''
CUDA_VISIBLE_DEVICES=2,3,4 accelerate launch --num_processes=3 inference_dreambooth.py \
  --model_path "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT" \
  --checkpoint_path "/m2v_intern/wangyuran/Bagel/ckpts/0801_omnigenmulti50000_imgtoken_wovit/0000500" \
  --eval_json_path "/m2v_intern/wangyuran/UNO/datasets/dreambench_multiip.json" \
  --save_path "/m2v_intern/wangyuran/Bagel/results_bench/dreambench/multiip" \
  --num_images_per_prompt 6 \
  --num_timesteps 50 \
  --cfg_text_scale 4.0 \
  --cfg_img_scale 1.0
'''