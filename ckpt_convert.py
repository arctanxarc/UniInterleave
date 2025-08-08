import os
import torch
import deepspeed
from safetensors.torch import save_file
from modeling.bagel import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from modeling.autoencoder import load_ae
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

model_path = "/m2v_intern/wangyuran/Bagel/CHECKPOINT/BAGEL-7B-MoT"
checkpoint_dir = "/m2v_intern/wangyuran/Bagel/ckpts/0003000"

# LLM config
llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
llm_config.qk_norm = True
llm_config.tie_word_embeddings = False
llm_config.layer_module = "Qwen2MoTDecoderLayer"
# Vit config
vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
vit_config.rope = False
vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
# VAE loading
vae_model, vae_config = load_ae(local_path=f"{model_path}/ae.safetensors")

# Build model
config = BagelConfig(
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

language_model = Qwen2ForCausalLM(llm_config)
vit_model      = SiglipVisionModel(vit_config)
model          = Bagel(language_model, vit_model, config)
model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

# Load from DeepSpeed checkpoint
ds_engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config={
        "train_micro_batch_size_per_gpu": 1  # 加上这一项即可
})[0]
ds_engine.load_checkpoint(checkpoint_dir, load_module_only=True)

# Save as safetensors
save_file(ds_engine.module.state_dict(), f"{checkpoint_dir}/model.safetensors")
print("✅ Saved model.safetensors!")
