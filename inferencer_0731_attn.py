# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import List, Dict, Optional, Union, Any

from PIL import Image
import torch

from data.data_utils import pil_img2rgb
from modeling.bagel.qwen2_navit import NaiveCache

import matplotlib.pyplot as plt
import os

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
    def update_context_text(self, text, gen_context, save_attn_map=False, hidden_states_layer_idx=None):
        # print("\n+++++++++++++++ update_context_text()")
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
        print(f"After updating text, kv_lens={kv_lens}, ropes={ropes}")

        past_key_values = self.model.forward_cache_update_text(past_key_values, save_attn_map=save_attn_map, hidden_states_layer_idx=hidden_states_layer_idx, **generation_input)        
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context, generation_input

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=True, vit=True):
        # print("\n+++++++++++++++ update_context_image()")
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
            past_key_values, packed_latent = self.model.forward_cache_update_vae(self.vae_model, past_key_values, save_latent=True, **generation_input)
            print(f"After updating vae, kv_lens={kv_lens}, ropes={ropes}")
            # for k, v in generation_input.items():
            #     print(f"------ {k}: {v}")
            vae_generation_input = generation_input.copy()
            
        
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
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)
            print(f"After updating vit, kv_lens={kv_lens}, ropes={ropes}")
            # for k, v in generation_input.items():
            #     print(f"------ {k}: {v}")

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context, vae_generation_input, packed_latent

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
        # for k, v in generation_input.items():
        #     print(f"------ {k}: {v}")
        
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

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):

            for input_idx, input_term in enumerate(input_lists):
                if isinstance(input_term, str):
                    cfg_text_context = deepcopy(gen_context)
                    gen_context, generation_input = self.update_context_text(input_term, gen_context, save_attn_map=True,  hidden_states_layer_idx=hidden_states_layer_idx)
                    cfg_img_context, _ = self.update_context_text(input_term, cfg_img_context)
                    text_token_ids = generation_input["packed_text_ids"]

                elif isinstance(input_term, Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context, vae_generation_input, packed_latent = self.update_context_image(input_term, gen_context, vae=not understanding_output)

                    if input_idx == 0:
                        image_tensor = vae_generation_input["padded_images"]

                    image_shapes = input_term.size[::-1]
                    cfg_text_context = deepcopy(gen_context)
                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")


            print(f"!!! len(self.model.language_model.model.attn_map_list)={len(self.model.language_model.model.attn_map_list)}")
            text_attn_map = self.model.language_model.model.attn_map_list[0]
            print(f"len(text_token_ids) = {len(text_token_ids)}")
            print(f"text_token_ids = {text_token_ids}")
            print(f"text_attn_map.shape = {text_attn_map.shape}")
            assert len(text_token_ids) == text_attn_map.shape[0]
            text = self.tokenizer.decode(text_token_ids)
            print(f"text = {text}")

            # w/o sp
            vae_token_num = 4096
            vae_2_token_num = 1024
            vit_token_num = 1369

            vae1_start = 1
            text_vae_attn_map_1 = text_attn_map[:, vae1_start:(vae1_start+vae_token_num)] # [9, 4096]
            text_vae_attn_map_1 = text_vae_attn_map_1.reshape(-1, 64, 64) # [9, 64, 64]

            vit1_start = vae1_start + vae_token_num + 2
            text_vit_attn_map_1 = text_attn_map[:, vit1_start:(vit1_start+vit_token_num)] # [9, 1369]

            vae2_start = vit1_start + vit_token_num + 2
            text_vae_attn_map_2 = text_attn_map[:, vae2_start:(vae2_start+vae_2_token_num)] # [9, 1024]
            text_vae_attn_map_2 = text_vae_attn_map_2.reshape(-1, 32, 32) # [9, 32, 32]

            vit2_start = vae2_start + vae_2_token_num + 2
            text_vit_attn_map_2 = text_attn_map[:, vit2_start:(vit2_start+vit_token_num)] # [9, 1371]


            

            save_dir = "vis_results_attn"
            os.makedirs(save_dir, exist_ok=True)

            def visualize_vit_attn_map(attn_map, prefix: str):
                """
                attn_map: Tensor of shape [N_text_token, 1369]
                Each row is the attention from one text token to nxn VIT patch grid
                """
                N_text, N_patch = attn_map.shape
                grid_H = grid_W = int(N_patch ** 0.5)
                assert grid_H * grid_W == N_patch, "VIT token数量必须为平方数"

                attn_map = attn_map.to(torch.float32)

                attn_mean = attn_map.mean(dim=0).reshape(grid_H, grid_W).cpu().numpy()

                plt.figure(figsize=(4, 4))
                plt.imshow(attn_mean, cmap="RdYlBu_r")
                plt.colorbar()
                plt.title(f"{prefix}")
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{prefix}.png"))
                plt.close()

            visualize_vit_attn_map(text_vit_attn_map_1, prefix=f"vit_attn_1_{hidden_states_layer_idx}")
            visualize_vit_attn_map(text_vit_attn_map_2, prefix=f"vit_attn_2_{hidden_states_layer_idx}")

