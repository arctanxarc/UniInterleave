'''
改写自 mip-adapter
'''
import argparse
import glob
import json
import os
import warnings
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import sklearn.preprocessing
import torch
from packaging import version
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from tqdm import tqdm


import pickle
import cv2
from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection, CLIPTextModelWithProjection

class CLIPCapDataset(torch.utils.data.Dataset):
    def __init__(self, data, append=False, prefix='A photo depicts'):
        self.data = data
        self.prefix = ''
        if append:
            self.prefix = prefix
            if self.prefix[-1] != ' ':
                self.prefix += ' '

    def __getitem__(self, idx):
        c_data = self.data[idx]
        c_data = clip.tokenize(self.prefix + c_data, truncate=True).squeeze()
        return {'caption': c_data}

    def __len__(self):
        return len(self.data)


def Convert(image):
    return image.convert("RGB")


class CLIPImageDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data
        # only 224x224 ViT-B/32 supported for now
        self.preprocess = self._transform_test(224)

    def _transform_test(self, n_px):
        return Compose([
            Resize(n_px, interpolation=Image.BICUBIC),
            CenterCrop(n_px),
            Convert,
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

    def __getitem__(self, idx):
        c_data = self.data[idx]
        image = Image.open(c_data)
        image = self.preprocess(image)
        return {'image': image}

    def __len__(self):
        return len(self.data)


class DINOImageDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data
        # only 224x224 ViT-B/32 supported for now
        self.preprocess = self._transform_test(224)

    def _transform_test(self, n_px):
        return Compose([
            Resize(256, interpolation=Image.BICUBIC),
            CenterCrop(n_px),
            Convert,
            ToTensor(),
            Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __getitem__(self, idx):
        c_data = self.data[idx]
        image = Image.open(c_data)
        image = self.preprocess(image)
        return {'image': image}

    def __len__(self):
        return len(self.data)


def extract_all_captions(captions, model, device, batch_size=256, num_workers=8, append=False):
    data = torch.utils.data.DataLoader(
        CLIPCapDataset(captions, append=append),
        batch_size=batch_size, num_workers=num_workers, shuffle=False)
    all_text_features = []
    with torch.no_grad():
        for b in data:
            b = b['caption'].to(device)
            all_text_features.append(model.encode_text(b).cpu().numpy())
    all_text_features = np.vstack(all_text_features)
    return all_text_features


def extract_all_images(images, model, datasetclass, device, batch_size=64, num_workers=8):
    data = torch.utils.data.DataLoader(
        datasetclass(images),
        batch_size=batch_size, num_workers=num_workers, shuffle=False)
    all_image_features = []
    with torch.no_grad():
        # for b in tqdm(data):
        for b in data:
            b = b['image'].to(device)
            if hasattr(model, 'encode_image'):
                if device == 'cuda':
                    b = b.to(torch.float16)
                all_image_features.append(model.encode_image(b).cpu().numpy())
            else:
                all_image_features.append(model(b).cpu().numpy())
    all_image_features = np.vstack(all_image_features)
    return all_image_features


def get_clip_score(model, images, candidates, device, append=False, w=1.0):
    '''
    get standard image-text clipscore.
    images can either be:
    - a list of strings specifying filepaths for images
    - a precomputed, ordered matrix of image features
    '''
    if isinstance(images, list):
        # need to extract image features
        images = extract_all_images(images, model, device)

    candidates = extract_all_captions(candidates, model, device, append=append)

    if version.parse(np.__version__) < version.parse('1.21'):
        images = sklearn.preprocessing.normalize(images, axis=1)
        candidates = sklearn.preprocessing.normalize(candidates, axis=1)
    else:
        images = images / np.sqrt(np.sum(images ** 2, axis=1, keepdims=True))
        candidates = candidates / np.sqrt(np.sum(candidates ** 2, axis=1, keepdims=True))

    per = w * np.clip(np.sum(images * candidates, axis=1), 0, None)
    return np.mean(per), per


def clipeval(image_dir, prompt, model, device):
    image_paths = [os.path.join(image_dir, path) for path in os.listdir(image_dir) if path.endswith(('.png', '.jpg', '.jpeg', '.tiff', '.JPG'))]
    candidates = [prompt]

    image_feats = extract_all_images(image_paths, model, CLIPImageDataset, device, batch_size=64, num_workers=8)

    _, per_instance_image_text = get_clip_score(model, image_feats, candidates, device) # (6,)

    scores = [float(clipscore) for clipscore in per_instance_image_text]

    return np.mean(scores), np.std(scores)


def clipeval_image(image_dir, refer_image_path, model, device):
    image_paths = [os.path.join(image_dir, path) for path in os.listdir(image_dir) if path.endswith(('.png', '.jpg', '.jpeg', '.tiff', '.JPG'))]

    image_feats = extract_all_images(image_paths, model, CLIPImageDataset, device, batch_size=64, num_workers=8) # (6, 512)
    image_feats_ref = extract_all_images([refer_image_path], model, CLIPImageDataset, device, batch_size=64, num_workers=8) # (1, 512)

    image_feats = image_feats / np.sqrt(np.sum(image_feats ** 2, axis=1, keepdims=True))
    image_feats_ref = image_feats_ref / np.sqrt(np.sum(image_feats_ref ** 2, axis=1, keepdims=True))
    res = image_feats @ image_feats_ref.T # (6, 1)
    return np.mean(res)


def dinoeval_image(image_dir, refer_image_path, model, device):
    image_paths = [os.path.join(image_dir, path) for path in os.listdir(image_dir) if path.endswith(('.png', '.jpg', '.jpeg', '.tiff', '.JPG'))]

    image_feats = extract_all_images(image_paths, model, DINOImageDataset, device, batch_size=64, num_workers=8)
    image_feats_ref = extract_all_images([refer_image_path], model, DINOImageDataset, device, batch_size=64, num_workers=8)

    image_feats = image_feats / np.sqrt(np.sum(image_feats ** 2, axis=1, keepdims=True))
    image_feats_ref = image_feats_ref / np.sqrt(np.sum(image_feats_ref ** 2, axis=1, keepdims=True))
    res = image_feats @ image_feats_ref.T
    return np.mean(res)


def evaluate_scores(pred_dir, refer_dir, save_score_path):
    device = 'cuda'
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    dino_model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True).to(device)
    dino_model.eval()

    clipt_score, clipi_score, dino_score = [], [], []
    sample_folders = [os.path.join(pred_dir, name) for name in os.listdir(pred_dir) if os.path.isdir(os.path.join(pred_dir, name))]
    print(f"find {len(sample_folders)} sample_folder")
    for sample_folder in tqdm(sample_folders):
        anno_jsonl_path = os.path.join(sample_folder, "metadata.jsonl")
        pred_image_dir = os.path.join(sample_folder, "samples")
        with open(anno_jsonl_path, "r", encoding="utf-8") as fp:
            anno_file = [json.loads(line) for line in fp]
        prompt = anno_file[0]["prompt"]
        refer_image_paths = anno_file[0]["image_paths"]
        for i, refer_path in enumerate(refer_image_paths):
            refer_image_paths[i] = os.path.join(refer_dir, refer_path)

        # clip-t
        comb_clipt_score, _ = clipeval(pred_image_dir, prompt, clip_model, device)

        # clip-i, dino-i
        comb_clipi_score, comb_dino_score = [], []
        for refer_image_path in refer_image_paths:
            cur_clipi_score = clipeval_image(pred_image_dir, refer_image_path, clip_model, device)
            cur_dino_score = dinoeval_image(pred_image_dir, refer_image_path, dino_model, device)
            comb_clipi_score.append(cur_clipi_score)
            comb_dino_score.append(cur_dino_score)
        comb_clipi_score = np.array(comb_clipi_score).mean()
        comb_dino_score = np.array(comb_dino_score).mean()

        # append
        clipt_score.append(comb_clipt_score)
        clipi_score.append(comb_clipi_score)
        dino_score.append(comb_dino_score)
        print('sample_folder : %s, clipt_score: %.4f, clipi_score: %.4f, dino_score: %.4f' % (sample_folder, comb_clipt_score, comb_clipi_score, comb_dino_score))
        save_score_dict = {
            'sample_folder': sample_folder,
            'clipt_score': str(comb_clipt_score),
            'clipi_score': str(comb_clipi_score),
            'dino_score': str(comb_dino_score),
        }
        with open(save_score_path, 'a') as file:
            json.dump(save_score_dict, file, indent=4)
            file.write("\n")  # 添加换行符，确保每个记录都在新的一行

    clipt_score = np.array(clipt_score).mean()
    clipi_score = np.array(clipi_score).mean()
    dino_score = np.array(dino_score).mean()

    return clipt_score, clipi_score, dino_score

def parse_args():
    parser = argparse.ArgumentParser("metric", add_help=False)
    parser.add_argument("--refer_dir", default="/m2v_intern/wangyuran/Bagel/eval/icg/dreambench/datasets", type=str)
    parser.add_argument("--pred_dir", default="/m2v_intern/wangyuran/Bagel/eval/icg/dreambench/results/multiip/0801_omnigenmulti50000_imgtoken_wovit_0000500_2.0", type=str)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    refer_dir = args.refer_dir
    pred_dir = args.pred_dir

    assert not os.path.exists(save_score_path)
    clipt_score, clipi_score, dino_score = evaluate_scores(os.path.join(pred_dir, "images"), refer_dir, save_score_path)
    print('clipt_score: %.4f, clipi_score: %.4f, dino_score: %.4f' % (clipt_score, clipi_score, dino_score))
    save_score_dict = {
        'sample_folder': 'average',  # 标记为平均结果
        'clipt_score': str(clipt_score),
        'clipi_score': str(clipi_score),
        'dino_score': str(dino_score),
    }
    save_score_path = os.path.join(pred_dir, 'all_score.json')
    with open(save_score_path, 'a') as file:
        json.dump(save_score_dict, file, indent=4)