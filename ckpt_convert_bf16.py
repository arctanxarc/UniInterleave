import torch
from safetensors.torch import load_file, save_file
import os

def convert_to_bf16(input_path, output_path=None):
    # 自动生成输出路径
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_bf16{ext}"

    # 加载模型权重
    print(f"Loading {input_path} ...")
    state_dict = load_file(input_path)

    # 转换为 bf16
    print("Converting to bfloat16 ...")
    bf16_state_dict = {k: v.to(torch.bfloat16) for k, v in state_dict.items()}

    # 保存
    print(f"Saving to {output_path} ...")
    save_file(bf16_state_dict, output_path)
    print("Done.")

if __name__ == "__main__":
    input_ckpt = "/m2v_intern/wangyuran/Bagel/ckpts/0721_fsdp_4_woema_data5000/0001000/model.safetensors"
    convert_to_bf16(input_ckpt)
