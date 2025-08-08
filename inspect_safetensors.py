
from safetensors.torch import safe_open
import sys
import json
import os

# 获取文件路径
safetensor_path = "/m2v_intern/wangyuran/Bagel/ckpts/0721_fsdp_4_woema_data5000/0000500/model.safetensors"
output_json = safetensor_path.replace(".safetensors", "_metadata.json")

# 读取 metadata
metadata = {}
with safe_open(safetensor_path, framework="pt", device="cpu") as f:
    for key in f.keys():
        tensor_info = f.get_tensor(key)
        metadata[key] = {
            "shape": list(tensor_info.shape),
            "dtype": str(tensor_info.dtype)
        }

# 保存为 JSON 文件
with open(output_json, "w", encoding="utf-8") as fout:
    json.dump(metadata, fout, indent=2)

print(f"✅ Metadata saved to {os.path.abspath(output_json)}")
