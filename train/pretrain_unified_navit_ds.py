import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import functools, yaml, wandb
from copy import deepcopy
from dataclasses import dataclass, field
from time import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import deepspeed

from transformers import HfArgumentParser, set_seed
from transformers.optimization import (
    get_constant_schedule_with_warmup,
    get_cosine_with_min_lr_schedule_with_warmup,
)


# from data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from data.dataset_multiip import MultimodalDataset, Omnigen2Dataset, PackedCollatorForGen, SequencePackingDataset
from data.data_utils import add_special_tokens
from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
    SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from train.train_utils import create_logger, get_latest_ckpt
from safetensors.torch import save_file, load_file



@dataclass
class ModelArguments:
    model_path: str = field(
        default="hf/BAGEL-7B-MoT",
        metadata={"help": "Path of the pretrained BAGEL model."}
    )
    llm_path: str = field(
        default="hf/Qwen2.5-0.5B-Instruct/",
        metadata={"help": "Path or HuggingFace repo ID of the pretrained Qwen2-style language model."}
    )
    llm_qk_norm: bool = field(
        default=True,
        metadata={"help": "Enable QK LayerNorm (qk_norm) inside the attention blocks."}
    )
    tie_word_embeddings: bool = field(
        default=False,
        metadata={"help": "Share input and output word embeddings (tied embeddings)."}
    )
    layer_module: str = field(
        default="Qwen2MoTDecoderLayer",
        metadata={"help": "Python class name of the decoder layer to instantiate."}
    )
    vae_path: str = field(
        default="flux/vae/ae.safetensors",
        metadata={"help": "Path to the pretrained VAE checkpoint for latent-space image generation."}
    )
    vit_path: str = field(
        default="hf/siglip-so400m-14-980-flash-attn2-navit/",
        metadata={"help": "Path or repo ID of the SigLIP Vision Transformer used for image understanding."}
    )
    max_latent_size: int = field(
        default=32,
        metadata={"help": "Maximum latent grid size (patches per side) for the VAE latent tensor."}
    )
    latent_patch_size: int = field(
        default=2,
        metadata={"help": "Spatial size (in VAE pixels) covered by each latent patch."}
    )
    vit_patch_size: int = field(
        default=14,
        metadata={"help": "Patch size (pixels) for the Vision Transformer encoder."}
    )
    vit_max_num_patch_per_side: int = field(
        default=70,
        metadata={"help": "Maximum number of ViT patches along one image side after cropping / resize."}
    )
    connector_act: str = field(
        default="gelu_pytorch_tanh",
        metadata={"help": "Activation function used in the latent-to-text connector MLP."}
    )
    interpolate_pos: bool = field(
        default=False,
        metadata={"help": "Interpolate positional embeddings when image resolution differs from pre-training."}
    )
    vit_select_layer: int = field(
        default=-2,
        metadata={"help": "Which hidden layer of the ViT to take as the visual feature (negative = from the end)."}
    )
    vit_rope: bool = field(
        default=False,
        metadata={"help": "Replace ViT positional encodings with RoPE."}
    )

    text_cond_dropout_prob: float = field(
        default=0.1,
        metadata={"help": "Probability of dropping text embeddings during training."}
    )
    vae_cond_dropout_prob: float = field(
        default=0.3,
        metadata={"help": "Probability of dropping VAE latent inputs during training."}
    )
    vit_cond_dropout_prob: float = field(
        default=0.3,
        metadata={"help": "Probability of dropping ViT visual features during training."}
    )


@dataclass
class DataArguments:
    prefetch_factor: int = field(
        default=2,
        metadata={"help": "How many batches each DataLoader worker pre-loads in advance."}
    )
    num_workers: int = field(
        default=4,
        metadata={"help": "Number of background workers for the PyTorch DataLoader."}
    )
    max_num_tokens_per_sample: int = field( # oom modify
        default=12288,
        metadata={"help": "Maximum tokens allowed in one raw sample; longer samples are skipped."}
    )
    max_num_tokens: int = field( # oom modify
        default=12288,
        metadata={"help": "Hard limit on tokens in a packed batch; flush if adding a sample would exceed it."}
    )
    prefer_buffer_before: int = field(
        default=16384,
        metadata={"help": "While batch length is below this, pop from the overflow buffer before new sampling."}
    )
    max_buffer_size: int = field(
        default=50,
        metadata={"help": "Maximum number of oversized samples kept in the overflow buffer."}
    )
    data_seed: int = field(
        default=42,
        metadata={"help": "Seed used when shuffling / sampling data shards to ensure reproducibility."}
    )
    dataset_name: str = field(
        default="custom",
        metadata={"help": "Seed used when shuffling / sampling data shards to ensure reproducibility."}
    )



@dataclass
class TrainingArguments:
    # ---------- 模态开关 ----------
    visual_gen: bool = field(default=True,  metadata={"help": "Train image generation branch."})
    visual_und: bool = field(default=False,  metadata={"help": "Train image understanding branch."})
    # ---------- 训练超参 ----------
    total_steps: int = field(default=500_000)
    warmup_steps: int = field(default=2_000, metadata={"help": "Linear warm-up steps."})
    lr: float       = field(default=2e-5,   metadata={"help": "Base learning-rate."})
    min_lr: float   = field(default=1e-7,   metadata={"help": "Lower-bound for cosine scheduler."})
    beta1: float    = field(default=0.9)
    beta2: float    = field(default=0.95)
    eps:   float    = field(default=1e-15)
    max_grad_norm: float = field(default=1.0)
    lr_scheduler: str   = field(default="cosine", metadata={"help": "cosine | constant"})
    # ---------- 权重系数 ----------
    ce_weight:  float = field(default=1.0)
    mse_weight: float = field(default=1.0)
    ce_loss_reweighting: bool = field(default=True)
    # ---------- EMA ----------
    ema: float = field(default=0.9999)
    # ---------- 频率 ----------
    log_every:  int = field(default=10)
    save_every: int = field(default=20)
    # ---------- 断点续训 ----------
    auto_resume:        bool   = field(default=False)
    resume_from:        str    = field(default="")
    resume_model_only:  bool   = field(default=True)
    finetune_from_hf:   bool   = field(default=True)
    finetune_from_ema:  bool   = field(default=False)
    # ---------- 结果目录 ----------
    results_dir:    str = field(default="./results")
    checkpoint_dir: str = field(default="./ckpts")
    # ---------- 日志 ----------
    wandb_project: str = field(default="Bagel")
    wandb_name:    str = field(default="bagel-deepspeed")
    wandb_runid:   str = field(default="0")
    wandb_resume:  str = field(default="allow")
    wandb_offline: bool = field(default=False)
    # ---------- 其它 ----------
    global_seed: int = field(default=42)
    use_flex:   bool = field(default=False, metadata={"help": "Enable FLEX (flash-ext friendly) packing algorithm for sequence data."})
    timestep_shift: float = field(
        default=1.0,
        metadata={"help": "Shift applied to diffusion timestep indices (for latent prediction)."}
    )
    # ---------- DeepSpeed ----------
    deepspeed_config: str = field(
        default="ds_config.json",
        metadata={"help": "Path to DeepSpeed JSON config file."}
    )
    local_rank: int = field(default=-1, metadata={"help": "For DeepSpeed or torch.distributed."})
    # --- module freezing ---
    freeze_llm: bool = field(
        default=True,
        metadata={"help": "Keep language-model weights fixed (no gradient updates)."}
    )
    freeze_vit: bool = field(
        default=True,
        metadata={"help": "Keep ViT weights fixed during training."}
    )
    freeze_vae: bool = field(
        default=True,
        metadata={"help": "Keep VAE weights fixed; only predict latents, don’t fine-tune encoder/decoder."}
    )
    freeze_und: bool = field(
        default=True,
        metadata={"help": "Freeze the visual understanding connector layers."}
    )
    copy_init_moe: bool = field(
        default=True,
        metadata={"help": "Duplicate initial MoE experts so each has identical initialisation."}
    )
    use_flex: bool = field(
        default=False,
        metadata={"help": "Enable FLEX (flash-ext friendly) packing algorithm for sequence data."}
    )

# --------------------------------------------------------------------------
#                               EMA 工具
# --------------------------------------------------------------------------
@torch.no_grad()
def ema_update(ema_model, src_model, decay: float = 0.9999):
    for p_ema, p in zip(ema_model.parameters(), src_model.parameters()):
        if not p.requires_grad:
            continue
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

def log_ema_parameters(logger, ema_model, prefix="[EMA]"):
    logger.info(f"{prefix} Listing EMA model parameters:")
    for name, param in ema_model.named_parameters():
        logger.info(f"{prefix} {name}: shape = {tuple(param.shape)} | requires_grad = {param.requires_grad}")


def main() -> None:
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    torch.autograd.set_detect_anomaly(True)
    # 1) 解析参数
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    # 2) 初始化分布式
    dist.init_process_group("nccl")
    local_rank = training_args.local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # 3) 日志 / W&B
    if dist.get_rank() == 0:
        os.makedirs(training_args.results_dir, exist_ok=True)
        os.makedirs(training_args.checkpoint_dir, exist_ok=True)
        logger = create_logger(training_args.results_dir, dist.get_rank())
        wandb.init(
            project=training_args.wandb_project,
            id=f"{training_args.wandb_name}-run{training_args.wandb_runid}",
            name=training_args.wandb_name,
            resume=training_args.wandb_resume,
            mode="offline" if training_args.wandb_offline else "online",
        )
        wandb.config.update({**vars(training_args), **vars(model_args), **vars(data_args)},allow_val_change=True)
    else:
        logger = create_logger(None, dist.get_rank())

    logger.info(f'Training arguments {training_args}')
    logger.info(f'Model arguments {model_args}')
    logger.info(f'Data arguments {data_args}')
    dist.barrier()

    # 4) 断点
    if training_args.auto_resume:
        resume_from = get_latest_ckpt(training_args.checkpoint_dir)
        resume_model_only = resume_from is None
    else:
        resume_from = training_args.resume_from
        resume_model_only = training_args.resume_model_only

    # 5) 随机种子
    set_seed(training_args.global_seed * dist.get_world_size() + dist.get_rank())

    # 6) 构建模型
    # 6-1 LLM
    if training_args.finetune_from_hf:
        logger.info("Load LLM config: finetune_from_hf...")
        llm_config = Qwen2Config.from_json_file(os.path.join(model_args.model_path, "llm_config.json"))
    else:
        logger.info("Load LLM config: finetune_from_local...")
        llm_config = Qwen2Config.from_pretrained(model_args.llm_path)
    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.freeze_und = training_args.freeze_und
    if training_args.finetune_from_hf:
        logger.info("Load LLM model: finetune_from_hf...")
        language_model = Qwen2ForCausalLM(llm_config)
    else:
        logger.info("Load LLM model: finetune_from_local...")
        language_model = Qwen2ForCausalLM.from_pretrained(model_args.llm_path, config=llm_config)
    if training_args.copy_init_moe:
        language_model.init_moe()

    # 6-2 ViT
    if training_args.visual_und:  
        if training_args.finetune_from_hf:
            logger.info("Load ViT config: finetune_from_hf...")
            vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_args.model_path, "vit_config.json"))
        else:
            logger.info("Load ViT config: finetune_from_local...")
            vit_config = SiglipVisionConfig.from_pretrained(model_args.vit_path)
        vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
        vit_config.rope = model_args.vit_rope
        if training_args.finetune_from_hf:
            logger.info("Load ViT model: finetune_from_hf...")
            vit_model = SiglipVisionModel(vit_config)
        else:
            logger.info("Load ViT model: finetune_from_local...")
            vit_model = SiglipVisionModel.from_pretrained(model_args.vit_path, config=vit_config)

    # 6-3 VAE
    if training_args.visual_gen:
        logger.info("Load VAE model...")
        vae_model, vae_config = load_ae(
            local_path=os.path.join(model_args.model_path, "ae.safetensors") 
            if training_args.finetune_from_hf else model_args.vae_path
        )
    logger.info(f'VAE config {vae_config}')

    # 6-4 BAGEL 
    config = BagelConfig(
        visual_gen=training_args.visual_gen,
        visual_und=training_args.visual_und,
        llm_config=llm_config, 
        vit_config=vit_config if training_args.visual_und else None,
        vae_config=vae_config if training_args.visual_gen else None,
        latent_patch_size=model_args.latent_patch_size,
        max_latent_size=model_args.max_latent_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act,
        interpolate_pos=model_args.interpolate_pos,
        timestep_shift=training_args.timestep_shift,
    )
    logger.info("Load Bagel model...")
    model = Bagel(
        language_model, 
        vit_model if training_args.visual_und else None, 
        config
    )
    if training_args.visual_und:
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    # tokenizer & 特殊 token
    tokenizer = Qwen2Tokenizer.from_pretrained(model_args.model_path if training_args.finetune_from_hf else model_args.llm_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    # maybe freeze something:
    logger.info("Freeze something...")
    if training_args.freeze_vae and training_args.visual_gen:
        for param in vae_model.parameters():
            param.requires_grad = False

    if training_args.freeze_vit and training_args.visual_und:
        model.vit_model.eval()
        for param in model.vit_model.parameters():
            param.requires_grad = False

    if training_args.freeze_llm:
        model.language_model.eval()
        for param in model.language_model.parameters():
            param.requires_grad = False

    # freeze_llm_layers_except = 2  # 保留前2层可训练
    # for i, block in enumerate(model.language_model.model.layers):
    #     if i < freeze_llm_layers_except:
    #         for name, param in block.named_parameters():
    #             if "self_attn" in name or "cross_attn" in name:
    #                 param.requires_grad = True
    #             else:
    #                 param.requires_grad = False
    #     else:
    #         for param in block.parameters():
    #             param.requires_grad = False


    # ---------------- 打印可训练参数 ----------------
    logger.info("Trainable parameters:")
    num_trainable = 0
    total_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            logger.info(f"  ✅ {name} | shape: {tuple(param.shape)} | #params: {param.numel()}")
            num_trainable += param.numel()
        else:
            logger.debug(f"  ❌ {name} | frozen")

    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {num_trainable:,} ({100. * num_trainable / total_params:.2f}%)")

    if resume_from and resume_model_only: # 只恢复模型权重，不恢复优化器、学习率调度器等训练状态（比如 EMA、全局步数等）
        logger.info(f"Loading model_state_dict from {resume_from}")
        sd = load_file(resume_from)
        model.load_state_dict(sd, strict=False) # 自动跳过不在模型结构中的多余参数，例如vit...


    # 7) DeepSpeed 初始化
    logger.info("Initialize deepspeed...")
    ds_engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config=training_args.deepspeed_config,
    )
    ds_engine.train()

    # # 8) EMA model 初始化（仅在 rank 0 上）
    # logger.info("Initialize EMA model...")
    # if dist.get_rank() == 0:
    #     with deepspeed.zero.GatheredParameters(ds_engine.module.parameters(), modifier_rank=0):
    #         logger.info("Initialize EMA model: deepcopy...")
    #         ema_model = deepcopy(ds_engine.module).eval().to(device)
    #         logger.info("Initialize EMA model: requires_grad = False...")
    #         for p in ema_model.parameters():
    #             p.requires_grad_(False)
    #         log_ema_parameters(logger, ema_model)
    # else:
    #     ema_model = None

    # 9) load global_step
    if resume_from and not resume_model_only:
        logger.info(f"DeepSpeed load_checkpoint from {resume_from}")
        load_ret = ds_engine.load_checkpoint(os.path.dirname(resume_from), tag=os.path.basename(resume_from))
        load_path, client_state = load_ret[0], load_ret[1]
        if load_path is None:
            logger.warning("❌ Failed to load checkpoint.")
        else:
            # 从 DeepSpeed 引擎内部获取 global_step
            try:
                global_step = ds_engine.global_steps
            except AttributeError:
                global_step = client_state.get("global_step", 0)
            logger.info(f"✅ Resume-train at step {global_step}")
    else:
        global_step = 0
        

    # 10) 数据集
    logger.info("Load raw_dataset...")
    if data_args.dataset_name == "custom":
        raw_dataset = MultimodalDataset(
            tokenizer=tokenizer, 
            jsonl_path="/m2v_intern/wangyuran/Bagel/data/data/0715_custom_dataset/data.jsonl", 
            image_root="/m2v_intern/wangyuran/Bagel/data/data/0715_custom_dataset/images"
        )
    elif data_args.dataset_name == "omnigen2":
        raw_dataset = Omnigen2Dataset(
            tokenizer=tokenizer, 
            jsonl_path="/m2v_intern/wangyuran/Bagel/data/data_preprocess/omnigen2/video_icgen_multi.jsonl", 
            image_root="/m2v_intern/wangyuran/Dataset/X2I2/images/video_icgen/images"
        )
    else:
        raise Exception(f"Unexpected dataset_name: {data_args.dataset_name}")
    
    collator = PackedCollatorForGen(
        tokenizer=tokenizer, 
        max_latent_size=model_args.max_latent_size,
        vae_image_downsample=model_args.latent_patch_size * vae_config.downsample,
        vit_patch_size=model_args.vit_patch_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        interpolate_pos=model_args.interpolate_pos)
    logger.info("Load packed_dataset...")
    packed_dataset = SequencePackingDataset(
        base_dataset=raw_dataset, 
        collator=collator,
        max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
        max_num_tokens=data_args.max_num_tokens
    )
    logger.info("Load train_loader...")
    train_loader = torch.utils.data.DataLoader(
        packed_dataset, 
        batch_size=None,  # 不会有额外的 1 维度
        shuffle=False,  # IterableDataset 不需要 shuffle
        num_workers=data_args.num_workers
    )

    # 11) 训练循环
    if training_args.visual_gen:
        vae_model.to(device).eval()

    start_time = time()
    ema_decay  = training_args.ema
    for step, batch in enumerate(train_loader, start=global_step):
        logger.info(f"--- step = {step} ---")
        batch = {k: (v.to(device) if torch.is_tensor(v) else v)for k, v in batch.items()}

        if step == 0:
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    logger.info(f"{key}: tensor shape = {tuple(value.shape)}, dtype = {value.dtype}")
                elif isinstance(value, list) and isinstance(value[0], torch.Tensor):
                    logger.info(f"{key}: list of {len(value)} tensors, shape[0] = {value[0].shape}")
                else:
                    logger.info(f"{key}: type = {type(value)}, value = {value[:3] if isinstance(value, list) else value}")

        ce_loss_weights = batch.pop("ce_loss_weights", None)

        # ---------------- 前向 ----------------
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if training_args.visual_gen:
                with torch.no_grad():
                    batch["padded_latent"] = vae_model.encode(batch.pop("padded_images")) # torch.Size([1, 16, 128, 128])
                    
            loss_dict = ds_engine(**batch)

        # ---------------- 计算总损失 ----------------
        loss = 0.0
        # --- CE ---
        ce = loss_dict["ce"]
        if ce is not None:
            total_ce_tokens = torch.tensor(len(batch['ce_loss_indexes']), device=device)
            dist.all_reduce(total_ce_tokens, op=dist.ReduceOp.SUM)
            if training_args.ce_loss_reweighting:
                ce = ce * ce_loss_weights
                total_ce_loss_weights = ce_loss_weights.sum()
                dist.all_reduce(total_ce_loss_weights, op=dist.ReduceOp.SUM)
                ce = ce.sum() * dist.get_world_size() / total_ce_loss_weights
            else:
                ce = ce.sum() * dist.get_world_size() / total_ce_tokens
            loss_dict["ce"] = ce.detach()
            loss = loss + ce * training_args.ce_weight
        else:
            # assert not training_args.visual_und
            loss_dict["ce"] = torch.tensor(0, device=device)
            total_ce_tokens = torch.tensor(0, device=device)

        # --- MSE ---
        if training_args.visual_gen:
            mse = loss_dict["mse"]
            total_mse_tokens = torch.tensor(len(batch['mse_loss_indexes']), device=device)
            dist.all_reduce(total_mse_tokens, op=dist.ReduceOp.SUM)
            mse = mse.mean(dim=-1).sum() * dist.get_world_size() / total_mse_tokens
            loss_dict["mse"] = mse.detach()
            loss = loss + mse * training_args.mse_weight
        else:
            assert not training_args.visual_gen
            loss_dict["mse"] = torch.tensor(0, device=device)
            total_mse_tokens = torch.tensor(0, device=device)

        # ---------------- 反向 & 更新 ----------------
        ds_engine.backward(loss)
        ds_engine.step()
        # ema_update(ema_model, ds_engine.module, decay=ema_decay)

        # ---------------- 日志 ----------------
        if step % training_args.log_every == 0 and dist.get_rank() == 0:
            elapsed = time() - start_time
            steps_per_sec = training_args.log_every / max(1e-6, elapsed)
            start_time = time()  # reset timer
            wandb_log = {k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()}
            wandb_log.update({"lr": scheduler.get_last_lr()[0], "sps": steps_per_sec, "step": step})
            logger.info(f"[{step:07d}] " + "  ".join(f"{k}={v:.4f}" for k, v in wandb_log.items() if isinstance(v, float)))
            wandb.log(wandb_log)

        # ---------------- 保存 ----------------
        if step > 0 and step % training_args.save_every == 0:
            tag = f"{step:07d}"
            logger.info("Saving Checkpoint...")
            # deepspeed 格式保存
            ds_engine.save_checkpoint(training_args.checkpoint_dir, tag=tag)
            # .safetensors 格式保存
            if dist.get_rank() == 0:
                ckpt_path = os.path.join(training_args.checkpoint_dir, tag, "model.safetensors")
                # 获取完整权重
                consolidated_sd = ds_engine._zero3_consolidated_16bit_state_dict()
                print("[rank0] Done.")
                save_file(consolidated_sd, ckpt_path)
            else:
                # 非 rank 0 也必须保持通信 alive
                ds_engine._zero3_consolidated_16bit_state_dict()  # dummy call to参与 gather
                print(f"[rank{dist.get_rank()}] Participated in consolidation.")

            # torch.save(ema_model.state_dict(), os.path.join(training_args.checkpoint_dir, tag, "ema.safetensors"))

        # 提前结束
        if step >= training_args.total_steps:
            break

    # 12) 结束
    if dist.get_rank() == 0:
        logger.info("Training finished 🎉")
        wandb.finish()
    dist.destroy_process_group()


# --------------------------------------------------------------------------
if __name__ == "__main__":
    main()
