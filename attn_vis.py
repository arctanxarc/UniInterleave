import os
import matplotlib.pyplot as plt
import torch

def visualize_multiple_images_token_attn_maps_uniform_color(
    attn_maps_dict: dict,  # {"img1": attn_map1, "img2": attn_map2}
    text_token_ids,
    tokenizer,
    save_root="attn_vis_all_uniform"
):
    """
    attn_maps_dict: dict[str, Tensor] where each Tensor is [num_tokens, 64, 64]
    text_token_ids: list[int] or tensor
    tokenizer: tokenizer with convert_ids_to_tokens
    """
    os.makedirs(save_root, exist_ok=True)
    
    # Convert all to float32 + find global min/max
    all_attn_maps = []
    for name, attn_map in attn_maps_dict.items():
        attn_maps_dict[name] = attn_map.detach().to(torch.float32).cpu()
        all_attn_maps.append(attn_maps_dict[name])
    all_cat = torch.cat(all_attn_maps, dim=0)  # [N1+N2, 64, 64]
    vmin, vmax = all_cat.min().item(), all_cat.max().item()
    # vmin, vmax = 0.0000, 2.9375
    print(f"[Unified Color Range] vmin={vmin:.4f}, vmax={vmax:.4f}")

    tokens = tokenizer.convert_ids_to_tokens(text_token_ids)

    # Save each token for each image separately
    for img_name, attn_map in attn_maps_dict.items():
        save_dir = os.path.join(save_root, img_name)
        os.makedirs(save_dir, exist_ok=True)
        for i, (token, heatmap) in enumerate(zip(tokens, attn_map)):
            plt.figure(figsize=(4, 4))
            plt.imshow(heatmap, cmap="hot", interpolation="nearest", vmin=vmin, vmax=vmax)
            plt.colorbar()
            plt.title(f"{img_name} - Token {i}: {token}")
            plt.axis("off")

            token_safe = token.replace("/", "_").replace("<", "").replace(">", "").replace("|", "").replace(" ", "_")
            filename = os.path.join(save_dir, f"attn_token_{i}_{token_safe}.png")
            plt.savefig(filename, bbox_inches="tight", dpi=200)
            plt.close()

        print(f"Saved {len(tokens)} attention maps for {img_name} to: {save_dir}")
