'''
Bagel/eval/icg/gen_images_mp_dreambench.py: 先为每个进程分配样本，再在每个进程处理中跳过已处理样本
gen_images_mp_dreambench_new.py: 先跳过已处理样本，再为每个进程分配样本
'''
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

import json
import argparse
from safetensors.torch import load_file

import torch
import torch.distributed as dist
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
from data.data_utils import add_special_tokens
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.autoencoder import load_ae
from PIL import Image
from modeling.bagel.qwen2_navit import NaiveCache
from inferencer_dreambench import InterleaveInferencer
from data.transforms import ImageTransform
from tqdm import tqdm

def move_generation_input_to_device(generation_input, device):
    for k, v in generation_input.items():
        if isinstance(v, torch.Tensor):
            generation_input[k] = v.to(device)
    return generation_input

def setup_distributed():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from datetime import timedelta
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=7200)) # 7200s=120min


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--metadata_file", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--num_images", type=int, default=4)
    parser.add_argument("--cfg_text_scale", type=float, default=4)
    parser.add_argument("--cfg_img_scale", type=float, default=1)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--max_latent_size", type=int, default=64)
    parser.add_argument('--model-path', type=str, required=True)
    args = parser.parse_args()

    setup_distributed()
    rank = int(os.environ['LOCAL_RANK']) # 或者 dist.get_rank()
    world_size = dist.get_world_size() # 4
    device = f"cuda:{rank}"

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    if rank == 0:
        print(f"Output images are saved in {output_dir}")

    config_path = "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT"
    llm_config = Qwen2Config.from_json_file(os.path.join(config_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(config_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=os.path.join(config_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
        latent_patch_size=2,
        max_latent_size=args.max_latent_size,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(config_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    max_mem_per_gpu = "80GiB"  # Modify it according to your GPU setting. On an A100, 80 GiB is sufficient to load on a single GPU.
    device_map = infer_auto_device_map(
        model,
        max_memory={rank: max_mem_per_gpu},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    print(f"Rank [{rank}]: device={device}, device_map = {device_map}") # OrderedDict([", 0"])

    same_device_modules = [
        'language_model.model.embed_tokens',
        'time_embedder',
        'latent_pos_embed',
        'vae2llm',
        'llm2vae',
        'connector',
        'vit_pos_embed'
    ]

    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
            else:
                device_map[k] = "cuda:0"
    else:
        first_device = device_map.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device

    print(f"device_map = {device_map}") # OrderedDict([", 0"])

    ckpt_file = "ema.safetensors" if "BAGEL-7B-MoT" in args.model_path else "model.safetensors"
    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(args.model_path, ckpt_file),
        device_map=device_map,
        offload_buffers=True,
        dtype=torch.bfloat16,
        offload_folder="/tmp/offload"
    ).eval()
    vae_model = vae_model.to(device).eval()
    gen_model = model


    # inference config
    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(image_stride=14, max_image_size=518, min_image_size=224)
    inferencer = InterleaveInferencer(
        model=model, 
        vae_model=vae_model, 
        tokenizer=tokenizer, 
        vae_transform=vae_transform, 
        vit_transform=vit_transform, 
        new_token_ids=new_token_ids
    )
    inference_hyper = dict(
        cfg_text_scale=args.cfg_text_scale,
        cfg_img_scale=args.cfg_img_scale,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        device=device
    )

    # load json file
    with open(args.metadata_file, "r", encoding="utf-8") as fp:
        metadatas = json.load(fp) 

    # 过滤掉已完成的样本（即 sample 目录下已有全部图片）
    remaining_metadatas = []
    for idx, metadata in enumerate(metadatas):
        outpath = os.path.join(output_dir, f"{idx:0>5}")
        sample_path = os.path.join(outpath, "samples")
        complete = True
        for i in range(args.num_images):
            if not os.path.exists(os.path.join(sample_path, f"{i:05}.png")):
                complete = False
                break
        if not complete:
            metadata["_original_index"] = idx  # 保留原始 index，用于命名等
            remaining_metadatas.append(metadata)
        else:
            if rank == 0:
                print(f"Skipping generation for idx: {idx}")

    prompts_per_gpu = (len(remaining_metadatas) + world_size - 1) // world_size
    start = rank * prompts_per_gpu
    end = min(start + prompts_per_gpu, len(remaining_metadatas))
    local_metadatas = remaining_metadatas[start:end]
    print(f"GPU {rank}: Processing {end - start} prompts (indices {start} to {end - 1})")

    # process each sample
    for local_idx, metadata in tqdm(enumerate(local_metadatas)):
        # process input
        idx = metadata["_original_index"]
        outpath = os.path.join(output_dir, f"{idx:0>5}")
        os.makedirs(outpath, exist_ok=True)
        prompt = metadata['prompt']
        image_paths = metadata['image_paths']
        input_list = []
        for image_path in image_paths:
            input_list.append(Image.open(os.path.join(args.image_dir, image_path)))
        input_list.append(prompt)
        print(f"GPU {rank} processing prompt {local_idx}/{end - start}: '{prompt}'")

        sample_path = os.path.join(outpath, "samples")
        os.makedirs(sample_path, exist_ok=True)

        with open(os.path.join(outpath, "metadata.jsonl"), "w", encoding="utf-8") as fp:
            json.dump(metadata, fp)

        # generate image
        for i in range(args.num_images):
            img = inferencer.interleave_inference(input_lists=input_list, **inference_hyper)
            img.save(os.path.join(sample_path, f"{i:05}.png"))

    print(f"GPU {rank} has completed all tasks")
    dist.barrier(device_ids=[rank])