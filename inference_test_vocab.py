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
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.bagel.qwen2_navit import NaiveCache
from modeling.autoencoder import load_ae
from safetensors.torch import load_file, safe_open
import random
import numpy as np
from inferencer import InterleaveInferencer
import json
import time
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"


checkpoint_path = "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT"
# checkpoint_path = "/m2v_intern/wangyuran/Bagel/ckpts/0721_fsdp_4_woema_omnigen50000/0003500"
# checkpoint_path = "/m2v_intern/wangyuran/Bagel/ckpts/0721_fsdp_4_woema_data5000/0001000"
think_flag = False
visual_und = True
cfg_img_scale = 1.0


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



print(f"original tokenizer length: {len(tokenizer)}") # 151665
print(f"language model vocab: {model.language_model.vocab_size}") # 152064
print(f"original language model embedding.shape: {model.language_model.model.embed_tokens.weight.shape}") # [152064， 3584]
print(f"original language model lm_head.shape: {model.language_model.lm_head.weight.shape}") # [152064， 3584]

special_tokens_dict = {
    "additional_special_tokens": ["<img>", "</img>", "<|image_1|>", "<|image_2|>", "<|image_3|>"]
}
tokenizer.add_special_tokens(special_tokens_dict)


print(f"after adding, tokenizer length: {len(tokenizer)}") # 151670
print(f"language model vocab: {model.language_model.vocab_size}") # 152064

print(tokenizer.convert_tokens_to_ids("<img>"))  # 151665
print(tokenizer.convert_tokens_to_ids("</img>"))  # 151666
print(tokenizer.convert_tokens_to_ids("<|image_1|>"))  # 151667
print(tokenizer.convert_tokens_to_ids("<|image_2|>"))  # 151668
print(tokenizer.convert_tokens_to_ids("<|image_3|>"))  # 151669