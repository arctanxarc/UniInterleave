import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import cv2

from modeling.autoencoder import load_ae
from data.transforms import ImageTransform
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights


import random
import json

from torchvision.transforms.functional import to_tensor, to_pil_image
from safetensors.torch import safe_open

from data.data_utils import add_special_tokens, patchify
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer

from typing import Optional
import time



def visualize_token_norm_on_image(
    image: Image.Image,
    norm_map: np.ndarray,
    out_path: str,
    colormap: str = "viridis",
    alpha_strength: float = 0.9,
    nonlinear_gamma: float = 2.2,
):
    heatmap_resized = cv2.resize(norm_map, image.size, interpolation=cv2.INTER_CUBIC)
    heatmap_norm = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min() + 1e-6)
    heatmap_norm = heatmap_norm ** nonlinear_gamma
    heatmap_norm = (heatmap_norm - heatmap_norm.min()) / (heatmap_norm.max() - heatmap_norm.min() + 1e-6)

    cmap = cm.get_cmap(colormap)
    heatmap_rgba = cmap(heatmap_norm)
    heatmap_rgba[..., 3] = heatmap_norm * alpha_strength

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].imshow(norm_map, cmap=colormap)
    axs[0].set_title("ViT Token L2 Norm Map")
    axs[0].axis("off")
    fig.colorbar(axs[0].images[0], ax=axs[0], fraction=0.046, pad=0.04)

    axs[1].imshow(image)
    axs[1].imshow(heatmap_rgba)
    axs[1].set_title("Overlay on Image")
    axs[1].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Saved L2 norm visualization to: {out_path}")



# ========= Set Seed =========
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ========= Model Configs & Loading =========
checkpoint_path = "/m2v_intern/wangyuran/Bagel/ckpts/0724_omnigen50000_imgtoken_wovit_llmhalf/0000500"
config_path = "/ytech_m2v5_hdd/CheckPoints/BAGEL-7B-MoT"
visual_und = True

llm_config = Qwen2Config.from_json_file(os.path.join(config_path, "llm_config.json"))
llm_config.qk_norm = True
llm_config.tie_word_embeddings = False
llm_config.layer_module = "Qwen2MoTDecoderLayer"

vit_config = SiglipVisionConfig.from_json_file(os.path.join(config_path, "vit_config.json"))
vit_config.rope = False
vit_config.num_hidden_layers -= 1

vae_model, vae_config = load_ae(local_path=os.path.join(config_path, "ae.safetensors"))

model_config = BagelConfig(
    visual_gen=True,
    visual_und=visual_und,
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
    model = Bagel(language_model, vit_model, model_config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

tokenizer = Qwen2Tokenizer.from_pretrained(config_path)
tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

vae_transform = ImageTransform(1024, 512, 16)
vit_transform = ImageTransform(image_stride=14, max_image_size=518, min_image_size=224)

max_mem_per_gpu = "80GiB"
device_map = infer_auto_device_map(
    model,
    max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
    no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
)

same_device_modules = [
    'language_model.model.embed_tokens',
    'time_embedder',
    'latent_pos_embed',
    'vae2llm',
    'llm2vae',
    'connector',
    'vit_pos_embed'
]
first_device = device_map.get(same_device_modules[0], "cuda:0")
for k in same_device_modules:
    device_map[k] = first_device

ckpt_file = "model.safetensors"
model = load_checkpoint_and_dispatch(
    model,
    checkpoint=os.path.join(checkpoint_path, ckpt_file),
    device_map=device_map,
    offload_buffers=True,
    dtype=torch.bfloat16,
    force_hooks=True,
    offload_folder="/tmp/offload"
)
model.eval()


# ====== Process Image ======
image_path = "/m2v_intern/wangyuran/demo/cup_phone.png"
prompt = "The woman is holding the phone."
image = Image.open(image_path)
image_tensor = vit_transform(image)

with torch.autocast("cuda", dtype=torch.bfloat16):
    vit_position_ids = model.get_flattened_position_ids(
        image_tensor.size(1), image_tensor.size(2),
        model.vit_patch_size, model.vit_max_num_patch_per_side
    )
    vit_tokens = patchify(image_tensor, model.vit_patch_size)
    packed_vit_tokens = vit_tokens
    packed_vit_position_ids = vit_position_ids
    vit_token_seqlens = torch.tensor([vit_tokens.shape[0]], dtype=torch.int)

    with torch.no_grad():
        cu_seqlens = torch.nn.functional.pad(torch.cumsum(vit_token_seqlens, dim=0), (1, 0)).to(torch.int32)
        max_seqlen = torch.max(vit_token_seqlens).item()
        vit_embeds = model.vit_model(
            packed_pixel_values=packed_vit_tokens,
            packed_flattened_position_ids=packed_vit_position_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )# [1369, 1152]
        vit_embeds = model.connector(vit_embeds)# [1369, 3584]
        l2_norm = vit_embeds.norm(dim=-1).float()  # [N]

        H, W = image_tensor.shape[1:]
        patch_size = model.vit_patch_size
        grid_H, grid_W = H // patch_size, W // patch_size
        norm_map = l2_norm.view(grid_H, grid_W).cpu().numpy()

# ====== Visualize ======
timestamp = time.strftime("%Y%m%d-%H%M%S")
filename = os.path.splitext(os.path.basename(image_path))[0]
out_path = f"./vis_results/{timestamp}_{filename}_token_norm.png"
visualize_token_norm_on_image(image=image, norm_map=norm_map, out_path=out_path)
