# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import List, Dict, Optional, Union, Any

from PIL import Image
import torch

from data.data_utils import pil_img2rgb
from modeling.bagel.qwen2_navit import NaiveCache


import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import matplotlib.cm as cm
import time

def compute_patch_text_similarity(patch_feats: torch.Tensor, text_feats: torch.Tensor) -> torch.Tensor:
    """
    patch_feats: [N_patch, D1]
    text_feats: [N_text, D2]
    return: similarity map [grid_H, grid_W]
    """
    text_feats = text_feats.to(patch_feats.device)

    patch_norm = patch_feats / patch_feats.norm(dim=-1, keepdim=True)
    text_norm = text_feats / text_feats.norm(dim=-1, keepdim=True)
    sim_matrix = patch_norm @ text_norm.T  # [N_patch, N_text]

    similarity_criterion = "max"
    print(f"similarity_criterion={similarity_criterion}")
    if similarity_criterion == "max":
        patch_sim = sim_matrix.max(dim=1).values.float()  # 每个 patch 与 text token 最大相似度
    elif similarity_criterion == "mean":
        patch_sim = sim_matrix.mean(dim=1).float()  # 每个 patch 与 text token 平均相似度
    
    return patch_sim

def compute_patch_text_similarity_norm(
    patch_feats: torch.Tensor,
    text_feats: torch.Tensor,
    norm_threshold_percentile: Optional[float] = 98.0
) -> torch.Tensor:
    """
    patch_feats: [N_patch, D]
    text_feats: [N_text, D]
    return: similarity map [N_patch]
    """

    device = patch_feats.device
    text_feats = text_feats.to(device)

    # normalize features
    patch_normed = patch_feats / patch_feats.norm(dim=-1, keepdim=True)
    text_normed = text_feats / text_feats.norm(dim=-1, keepdim=True)

    # cosine similarity
    sim_matrix = patch_normed @ text_normed.T  # [N_patch, N_text]
    similarity_criterion = "max"
    print(f"similarity_criterion={similarity_criterion}")
    if similarity_criterion == "max":
        patch_sim = sim_matrix.max(dim=1).values.float()  # 每个 patch 与 text token 最大相似度
    elif similarity_criterion == "mean":
        patch_sim = sim_matrix.mean(dim=1).float()  # 每个 patch 与 text token 平均相似度

    # compute patch token l2 norm
    patch_l2 = patch_feats.norm(dim=-1)  # [N_patch]
    mean = patch_l2.mean()
    std = patch_l2.std()
    threshold = mean + 2.0 * std  # 设置为2倍标准差外

    # mask out high norm tokens
    mask = patch_l2 < threshold  # [N_patch]
    patch_sim = patch_sim * mask  # set masked positions to 0

    return patch_sim, patch_l2.detach().cpu(), mask.detach().cpu()



def visualize_similarity_on_image(
    image: Image.Image,
    sim_map: np.ndarray,
    out_path: str,
    colormap: str = "RdYlBu_r",
    alpha_strength: float = 0.9,
    nonlinear_gamma: float = 2.5,
    threshold: float = 0.8,
    hidden_states_layer_idx=None,

):
    # sim_mean = round(np.mean(sim_map), 2)
    # sim_vmin = round(sim_mean - 0.02, 2)
    # sim_vmax = round(sim_mean + 0.04, 2)

    # sim_vmin = round(np.percentile(sim_map, 10), 2)
    # sim_vmax = round(np.percentile(sim_map, 95), 2)

    sim_vmin = round(np.percentile(sim_map, 25), 3)
    sim_vmax = round(np.percentile(sim_map, 95), 3)
    
    # 1. resize sim_map to match image size
    heatmap_resized = cv2.resize(sim_map, image.size, interpolation=cv2.INTER_CUBIC)

    # 2. Normalize for colorbar display (linear)
    heatmap_for_colorbar = np.clip(heatmap_resized, sim_vmin, sim_vmax)

    # 3. Normalize for overlay with gamma adjustment
    heatmap_norm = np.clip((heatmap_resized - sim_vmin) / (sim_vmax - sim_vmin + 1e-6), 0, 1)
    heatmap_norm_gamma = heatmap_norm ** nonlinear_gamma

    # 4. RGBA colormap
    cmap = cm.get_cmap(colormap)
    heatmap_rgba = cmap(heatmap_norm_gamma)
    alpha_map = heatmap_norm * alpha_strength
    alpha_map = np.where(heatmap_resized > threshold, alpha_map, 0.0)
    heatmap_rgba[..., 3] = alpha_map

    # 5. Plot
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    im0 = axs[0].imshow(heatmap_for_colorbar, cmap=colormap, vmin=sim_vmin, vmax=sim_vmax)
    axs[0].set_title(f"Similarity Map {hidden_states_layer_idx} {sim_vmin}-{sim_vmax}")
    fig.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)
    axs[0].axis("off")

    axs[1].imshow(image)
    axs[1].imshow(heatmap_rgba)
    axs[1].set_title("Overlay on RGB Image")
    axs[1].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(f"{out_path}_{sim_vmin}_{sim_vmax}.png", dpi=300)
    plt.close()
    print(f"✅ Saved heatmap to: {out_path}_{sim_vmin}_{sim_vmax}.png")


def visualize_patch_l2_norm(
    image: Image.Image,
    patch_l2: torch.Tensor,
    mask: torch.Tensor,
    out_path: str,
    colormap: str = "viridis"
):
    patch_l2_map = patch_l2.view(int(np.sqrt(len(patch_l2))), -1).numpy()
    mask_map = mask.view(int(np.sqrt(len(mask))), -1).numpy()

    patch_l2_resized = cv2.resize(patch_l2_map, image.size, interpolation=cv2.INTER_CUBIC)
    mask_resized = cv2.resize(mask_map.astype(np.float32), image.size, interpolation=cv2.INTER_NEAREST)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    im0 = axs[0].imshow(patch_l2_map, cmap=colormap)
    axs[0].set_title("Patch L2 Norm")
    fig.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)
    axs[0].axis("off")

    axs[1].imshow(image)
    axs[1].imshow(patch_l2_resized, cmap=colormap, alpha=0.6)
    axs[1].set_title("Overlay on Image")
    axs[1].axis("off")

    axs[2].imshow(image)
    axs[2].imshow(mask_resized, cmap="gray", alpha=0.6)
    axs[2].set_title("Kept Region Mask")
    axs[2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Saved l2 norm visualization to: {out_path}")



VLM_THINK_SYSTEM_PROMPT = '''You should first think about the reasoning process in the mind and then provide the user with the answer. 
The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here'''

GEN_THINK_SYSTEM_PROMPT = '''You should first think about the planning process in the mind and then generate the image. 
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here'''


class InterleaveInferencer:
    def __init__(self, model, vae_model, tokenizer, vae_transform, vit_transform, new_token_ids):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.vae_transform = vae_transform
        self.vit_transform = vit_transform
        self.new_token_ids = new_token_ids
        
    def init_gen_context(self): 
        gen_context = {
            'kv_lens': [0],
            'ropes': [0],
            'past_key_values': NaiveCache(self.model.config.llm_config.num_hidden_layers),
        }
        return gen_context

    @torch.no_grad()
    def update_context_text(self, text, gen_context, hidden_states_layer_idx):
        # used for interleave data, currently only support 1 data inference, 
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        # print("--- update text ---")
        # print(f"Before updating text, kv_lens={kv_lens}, ropes={ropes}")
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes, 
            prompts=[text],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        # print(f"After updating text, kv_lens={kv_lens}, ropes={ropes}")

        past_key_values = self.model.forward_cache_update_text(past_key_values, hidden_states_layer_idx=hidden_states_layer_idx, **generation_input)        
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context

    @torch.no_grad()
    def update_context_image(self, image, gen_context, hidden_states_layer_idx, vae=True, vit=True):
        # used for interleave data, currently only support 1 data inference, 

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes =  gen_context['ropes']

        if vae:
            # print("--- update vae ---")
            # print(f"Before updating vae, kv_lens={kv_lens}, ropes={ropes}")
            ## update vae
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes, 
                images=[image],
                transforms=self.vae_transform, 
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, hidden_states_layer_idx=hidden_states_layer_idx, **generation_input)
            # print(f"After updating vae, kv_lens={kv_lens}, ropes={ropes}")
            # for k, v in generation_input.items():
            #     print(f"------ {k}: {v}")
            
        
        if vit:
            ## update vit
            # print("--- update vit ---")
            # print(f"Before updating vit, kv_lens={kv_lens}, ropes={ropes}")
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes, 
                images=[image],
                transforms=self.vit_transform, 
                new_token_ids=self.new_token_ids,
            )
            # print(f"########### append packed_vit_tokens , shape={generation_input['packed_vit_tokens'].shape}###########")
            past_key_values = self.model.forward_cache_update_vit(past_key_values, hidden_states_layer_idx=hidden_states_layer_idx, **generation_input)
            # print(f"After updating vit, kv_lens={kv_lens}, ropes={ropes}")
            # for k, v in generation_input.items():
            #     print(f"------ {k}: {v}")

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context

    @torch.no_grad()
    def gen_image(
        self, 
        image_shape, 
        gen_context, 
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,

        cfg_text_precontext=None, 
        cfg_img_precontext=None, 
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        
        num_timesteps=50, 
        timestep_shift=3.0
    ):
        # print(cfg_renorm_type)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        # print("--- gen_image ---")
        # print(f"kv_lens={kv_lens}, ropes={ropes}")
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes, 
            image_sizes=[image_shape], 
            new_token_ids=self.new_token_ids,
        )
        # print("### prepare_vae_latent ###")
        for k, v in generation_input.items():
            print(f"------ {k}: {v}")
        
        # text cfg
        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        kv_lens_cfg = cfg_text_precontext['kv_lens']
        ropes_cfg = cfg_text_precontext['ropes']
        
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg, 
            image_sizes=[image_shape], 
        )
        # print("### text cfg ###")
        # print(f"kv_lens_cfg={kv_lens_cfg}, ropes_cfg={ropes_cfg}")
        # print(f"generation_input_cfg_text = {generation_input_cfg_text}")

        # img cfg
        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        kv_lens_cfg = cfg_img_precontext['kv_lens']
        ropes_cfg = cfg_img_precontext['ropes']
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg, 
            image_sizes=[image_shape], 
        )
        # print("### img cfg ###")
        # print(f"kv_lens_cfg={kv_lens_cfg}, ropes_cfg={ropes_cfg}")
        # print(f"generation_input_cfg_img = {generation_input_cfg_img}")

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
        )

        image = self.decode_image(unpacked_latent[0], image_shape)
        return image

        
    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample

        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size, self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size, w * self.model.latent_patch_size)
        image = self.vae_model.decode(latent)
        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())

        return image

    @torch.no_grad()
    def gen_text(self, gen_context, max_length: int = 500, do_sample: bool = True, temperature: float = 1.0):
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            end_token_id=self.new_token_ids['eos_token_id'],
            **generation_input,
        )
        output = self.tokenizer.decode(unpacked_latent[:,0])
        output = output.split('<|im_end|>')[0].split('<|im_start|>')[1]
        return output



        
    @torch.no_grad()
    def interleave_inference(
        self,
        input_lists: List[Union[str, Image.Image]],
        think=False,
        understanding_output=False,

        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(1024, 1024),
        hidden_states_layer_idx=None
    ) -> List[Union[str, Image.Image]]:

        output_list = []
        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context)
        cfg_img_context = deepcopy(gen_context)

        self.model.language_model.model.packed_query_sequence_list = []
        self.model.packed_vit_token_embed_list = []
        self.model.packed_text_embedding_list = []

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if think:
                if understanding_output:
                    system_prompt = VLM_THINK_SYSTEM_PROMPT 
                else:
                    system_prompt = GEN_THINK_SYSTEM_PROMPT
                gen_context = self.update_context_text(system_prompt, gen_context, hidden_states_layer_idx=hidden_states_layer_idx)
                cfg_img_context = self.update_context_text(system_prompt, cfg_img_context, hidden_states_layer_idx=hidden_states_layer_idx)

            for input_term in input_lists:
                if isinstance(input_term, str):
                    cfg_text_context = deepcopy(gen_context)
                    gen_context = self.update_context_text(input_term, gen_context, hidden_states_layer_idx=hidden_states_layer_idx)
                    cfg_img_context = self.update_context_text(input_term, cfg_img_context, hidden_states_layer_idx=hidden_states_layer_idx)

                elif isinstance(input_term, Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context = self.update_context_image(input_term, gen_context, vae=not understanding_output, hidden_states_layer_idx=hidden_states_layer_idx)

                    image_shapes = input_term.size[::-1]
                    cfg_text_context = deepcopy(gen_context)

                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")

                # print(f"##### input_term = {input_term} #####")
                # print(f"gen_context=\t{gen_context}")
                # print(f"cfg_text_context=\t{cfg_text_context}")
                # print(f"cfg_img_context=\t{cfg_img_context}")

            if think:
                gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)
                gen_context = self.update_context_text(gen_text, gen_context, hidden_states_layer_idx=hidden_states_layer_idx)
                output_list.append(gen_text)

            
            packed_query_sequence_list = self.model.language_model.model.packed_query_sequence_list
            print(f"len(packed_query_sequence_list) = {len(packed_query_sequence_list)}") # 6
            
            

            #############################
            image_type = "vit_hidden_states"
            text_type = "text_hidden_states"
            
            norm_flag = False
            #############################

            if image_type == "vit_hidden_states":
                vit_feats_1 = packed_query_sequence_list[1][1:-1, :].to(torch.float32) # [1369, 3584]
                vit_feats_2 = packed_query_sequence_list[3][1:-1, :].to(torch.float32) # [1369, 3584]
            elif image_type == "vit_embedding":
                print(f"len(packed_vit_token_embed_list) = {len(self.model.packed_vit_token_embed_list)}")
                vit_feats_1 = self.model.packed_vit_token_embed_list[0].to(torch.float32) # [1369, 3584]
                vit_feats_2 = self.model.packed_vit_token_embed_list[1].to(torch.float32) # [1369, 3584]

            if text_type == "text_embedding":
                packed_text_embedding = self.model.packed_text_embedding_list[0] # [9, 3584]
                text_feats = packed_text_embedding # [9, 3584]
                print(f"len(packed_text_embedding_list) = {len(self.model.packed_text_embedding_list)}") # 2
            elif text_type == "text_embedding_pure":
                packed_text_embedding = self.model.packed_text_embedding_list[0] # [9, 3584]
                text_feats = packed_text_embedding[1:-1, :] # [7, 3584]
                print(f"len(packed_text_embedding_list) = {len(self.model.packed_text_embedding_list)}") # 2
            elif text_type == "text_hidden_states":
                packed_query_sequence_text = packed_query_sequence_list[-2] # [9, 3584]
                text_feats = packed_query_sequence_text[:, :].to(torch.float32) # [9, 3584]
            elif text_type == "text_hidden_states_last":
                packed_query_sequence_text = packed_query_sequence_list[-2] # [9, 3584]
                text_feats = packed_query_sequence_text[-1:, :].to(torch.float32) # [1, 3584]
            elif text_type == "all_hidden_states":
                text_feats = torch.cat(packed_query_sequence_list[:-1], dim=0).to(torch.float32) # [x, 3584]
            elif text_type == "vit_hidden_states":
                text_feats = torch.cat(packed_query_sequence_list[:-1], dim=0).to(torch.float32) # [x, 3584]
                text_feats_1 = packed_query_sequence_list[1][1:-1, :].to(torch.float32)
                text_feats_2 = packed_query_sequence_list[3][1:-1, :].to(torch.float32)

            if text_type == "vit_hidden_states":
                print(f"text_feats_1.shape = {text_feats_1.shape} text_feats_2.shape = {text_feats_2.shape}")
                # 相似度: vit embedding vs. text hidden states
                sim_map_1 = compute_patch_text_similarity(vit_feats_1, text_feats_1)
                sim_map_2 = compute_patch_text_similarity(vit_feats_2, text_feats_2)
            else:
                print(f"text_feats.shape = {text_feats.shape}")
                if norm_flag:
                    sim_map_1, patch_l2_1, mask_1 = compute_patch_text_similarity_norm(vit_feats_1, text_feats)
                    sim_map_2, patch_l2_2, mask_2 = compute_patch_text_similarity_norm(vit_feats_2, text_feats)
                else:
                    # 相似度: vit embedding vs. text hidden states
                    sim_map_1 = compute_patch_text_similarity(vit_feats_1, text_feats)
                    sim_map_2 = compute_patch_text_similarity(vit_feats_2, text_feats)

            # 还原为2D热力图
            N_patch = vit_feats_1.shape[0]
            grid_size = int(np.sqrt(N_patch))  # 如 37x37
            patch_sim_map_1 = sim_map_1.view(grid_size, grid_size).cpu().numpy() # (37, 37)
            print(f"patch_sim_map_1.shape={patch_sim_map_1.shape}")
            N_patch = vit_feats_2.shape[0]
            grid_size = int(np.sqrt(N_patch))
            patch_sim_map_2 = sim_map_2.view(grid_size, grid_size).cpu().numpy()
            print(f"patch_sim_map_2.shape={patch_sim_map_2.shape}")

            # 可视化
            image1 = input_lists[0]
            image2 = input_lists[1]
            timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
            visualize_similarity_on_image(
                image=image1,
                sim_map=patch_sim_map_1,
                out_path=f"./vis_results/{timestamp}_{text_type}_{hidden_states_layer_idx}_sim_1",
                hidden_states_layer_idx=hidden_states_layer_idx
            )

            visualize_similarity_on_image(
                image=image2,
                sim_map=patch_sim_map_2,
                out_path=f"./vis_results/{timestamp}_{text_type}_{hidden_states_layer_idx}_sim_2",
                hidden_states_layer_idx=hidden_states_layer_idx
            )

            if norm_flag:
                # 可视化 patch l2 norm
                visualize_patch_l2_norm(
                    image=image1,
                    patch_l2=patch_l2_1,
                    mask=mask_1,
                    out_path=f"./vis_results/{timestamp}_{text_type}_{hidden_states_layer_idx}_vit1_norm.png"
                )
                visualize_patch_l2_norm(
                    image=image2,
                    patch_l2=patch_l2_2,
                    mask=mask_2,
                    out_path=f"./vis_results/{timestamp}_{text_type}_{hidden_states_layer_idx}_vit2_norm.png"
                )

                # ===== 新增：计算两个 ViT feature 的 L2 norm =====
                vit_l2_1 = vit_feats_1.norm(dim=-1)  # [N_patch]
                vit_l2_2 = vit_feats_2.norm(dim=-1)  # [N_patch]

                patch_l2_map_1 = vit_l2_1.view(grid_size, grid_size).cpu().numpy()
                patch_l2_map_2 = vit_l2_2.view(grid_size, grid_size).cpu().numpy()

                # 可视化 L2 范数热力图
                visualize_similarity_on_image(
                    image=image1,
                    sim_map=patch_l2_map_1,
                    out_path=f"./vis_results/{timestamp}_{text_type}_{hidden_states_layer_idx}_vit1_norm2.png",
                    colormap="viridis",
                    threshold=0.1,
                )

                visualize_similarity_on_image(
                    image=image2,
                    sim_map=patch_l2_map_2,
                    out_path=f"./vis_results/{timestamp}_{text_type}_{hidden_states_layer_idx}_vit2_norm2.png",
                    colormap="viridis",
                    threshold=0.1,
                )

            # text token hidden states l2 norm
            # text_norm = text_feats.norm(dim=-1)  # [N_text]


    
    def __call__(
        self, 
        image: Optional[Image.Image] = None, 
        text: Optional[str] = None, 
        **kargs
    ) -> Dict[str, Any]:
        output_dict = {'image': None, 'text': None}

        if image is None and text is None:
            print('Please provide at least one input: either an image or text.')
            return output_dict

        input_list = []
        if image is not None:
            input_list.append(image)
        if text is not None:
            input_list.append(text)

        output_list = self.interleave_inference(input_list, **kargs)

        for i in output_list:
            if isinstance(i, Image.Image):
                output_dict['image'] = i
            elif isinstance(i, str):
                output_dict['text'] = i
        return output_dict
