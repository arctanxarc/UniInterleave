import os
from copy import deepcopy
from typing import (
    Any,
    AsyncIterable,
    Callable,
    Dict,
    Generator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)
import requests
from io import BytesIO

from PIL import Image
import torch
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

from data.transforms import ImageTransform
from data.data_utils import pil_img2rgb, add_special_tokens
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2ForCausalLM, Qwen2Config, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.bagel.qwen2_navit import NaiveCache
from modeling.autoencoder import load_ae
from safetensors.torch import load_file, safe_open
import random
import numpy as np
from inferencer_0731_hidden_wovae_bos import InterleaveInferencer
import json
import time
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "7"


checkpoint_path = "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT"
# checkpoint_path = "/m2v_intern/wangyuran/Bagel/ckpts/0715_input_order_9728/0004500"
think_flag = False
visual_und = True


model_path = "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT"
# LLM config preparing
llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
llm_config.qk_norm = True
llm_config.tie_word_embeddings = False
llm_config.layer_module = "Qwen2MoTDecoderLayer"
# ViT config preparing
vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
vit_config.rope = False
vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
# VAE loading
vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

# Bagel config preparing
config = BagelConfig(
    visual_gen=True,
    visual_und=visual_und,
    llm_config=llm_config, 
    vit_config=vit_config if visual_und else None,
    vae_config=vae_config,
    vit_max_num_patch_per_side=70,
    connector_act='gelu_pytorch_tanh',
    latent_patch_size=2,
    max_latent_size=64,
)

with init_empty_weights():
    language_model = Qwen2ForCausalLM(llm_config)
    vit_model      = SiglipVisionModel(vit_config)
    model          = Bagel(language_model, vit_model if visual_und else None, config)
    if visual_und:
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

# Tokenizer Preparing
tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

# Image Transform Preparing
vae_transform = ImageTransform(1024, 512, 16)
# vit_transform = ImageTransform(980, 224, 14)
vit_transform = ImageTransform(image_stride=14, max_image_size=518, min_image_size=224)
# self.transform_cond = ImageTransform(image_stride=16, max_image_size=512, min_image_size=512) # 768


max_mem_per_gpu = "80GiB"  # Modify it according to your GPU setting. On an A100, 80 GiB is sufficient to load on a single GPU.
device_map = infer_auto_device_map(
    model,
    max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
    no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
)
print(device_map)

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


if "BAGEL-7B-MoT" not in checkpoint_path:
    model_keys = set([k for k, _ in model.named_parameters()])
    # for key in model_keys:
    #     print(key)

    # 获取权重文件中的键名
    with safe_open(os.path.join(checkpoint_path, "model.safetensors"), framework="pt", device="cpu") as f:
        file_keys = set(f.keys())

    # 打印不匹配的 key（模型中存在但文件中没有）
    missing_keys = model_keys - file_keys
    extra_keys = file_keys - model_keys

    print(f"❌ Missing keys ({len(missing_keys)}):")
    for k in sorted(missing_keys):
        print(" -", k)

    print(f"⚠️ Extra keys ({len(extra_keys)}):")
    for k in sorted(extra_keys):
        print(" -", k)

ckpt_file = "ema.safetensors" if "BAGEL-7B-MoT" in checkpoint_path else "model.safetensors"
model = load_checkpoint_and_dispatch(
    model,
    checkpoint=os.path.join(checkpoint_path, ckpt_file),
    device_map=device_map,
    offload_buffers=True,
    dtype=torch.bfloat16,
    force_hooks=True,
    offload_folder="/tmp/offload"
)

model = model.eval()
print('Model loaded')

inferencer = InterleaveInferencer(
    model=model, 
    vae_model=vae_model, 
    tokenizer=tokenizer, 
    vae_transform=vae_transform, 
    vit_transform=vit_transform, 
    new_token_ids=new_token_ids
)

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

input_list = [
    # Image.open('/m2v_intern/wangyuran/demo/woman_2.png'),
    # Image.open('/m2v_intern/wangyuran/demo/umbrella.png'),
    # "The woman <img><|image_1|></img> holds the umbrella <img><|image_2|></img>."

    # Image.open('/m2v_intern/wangyuran/demo/man_2.png'),
    # Image.open('/m2v_intern/wangyuran/demo/woman_2.png'),
    # "The man <img><|image_1|></img> and the woman <img><|image_2|></img> are running in the forest."

    # Image.open('/m2v_intern/wangyuran/demo/man_2.png'),
    # "The man <img><|image_1|></img> is running in the forest."

    # Image.open('/m2v_intern/wangyuran/demo/man_2.png'),
    # Image.open('/m2v_intern/wangyuran/demo/woman_2.png'),
    # "A man and a woman are running in the forest."

    # Image.open('/m2v_intern/wangyuran/demo/woman_2.png'),
    # Image.open('/m2v_intern/wangyuran/demo/umbrella.png'),
    # "A woman is holding an umbrella."

    Image.open('/m2v_intern/wangyuran/demo/woman_2.png'),
    Image.open('/m2v_intern/wangyuran/demo/cup_phone.png'),
    "The woman is holding the phone."

]


inference_hyper = dict(
    cfg_text_scale=4.0,
    cfg_img_scale=1.0,
    cfg_interval=[0.4, 1.0],
    timestep_shift=3.0,
    num_timesteps=50,
    cfg_renorm_min=0.0,
    cfg_renorm_type="global",
    think=think_flag,
    understanding_output=True
)
print('-'*10)
output_dict = inferencer.interleave_inference(input_lists=input_list, **inference_hyper)

ckpt_name = checkpoint_path.split("/")[-2] if "BAGEL-7B-MoT" not in checkpoint_path else ""
step = os.path.basename(checkpoint_path)
timestamp = time.strftime("%Y%m%d-%H%M", time.localtime())
save_path = f"/m2v_intern/wangyuran/Bagel/results/{ckpt_name}_{step}_{timestamp}"

if think_flag is False:
    output_dict[0].save(f"{save_path}.png")
else:
    for idx, item in enumerate(output_dict):
        if isinstance(item, str):
            print(item)
            with open(f"{save_path}.jsonl", 'w', encoding='utf-8') as fp:
                fp.writelines(json.dumps(item, ensure_ascii=False) + '\n')
        else:
            item.save(f"{save_path}_{idx}.png")

