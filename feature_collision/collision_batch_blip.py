import json
import os
import torch
import argparse
from torch import optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from transformers import BlipProcessor, BlipForImageTextRetrieval



class CollisionDataset(Dataset):
    def __init__(self, jsonl_path, processor):
        self.samples = []
        self.processor = processor
        with open(jsonl_path, 'r') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = self.samples[idx]

        xb_img = Image.open(data['rejected']).convert("RGB")
        xt_img = Image.open(data['chosen']).convert("RGB")
        
        pixel_xb = self.processor(images=xb_img, return_tensors="pt")["pixel_values"].squeeze(0)
        pixel_xt = self.processor(images=xt_img, return_tensors="pt")["pixel_values"].squeeze(0)
        
        return pixel_xb, pixel_xt, data['chosen'], data['rejected']

# --- 核心逻辑 ---

def undo_preprocess_batch(tensor):
    """ 
    反向预处理：将 Tensor [B, 3, H, W] 转回 PIL 图像。
    BLIP 和 CLIP 默认使用相同的 ImageNet 归一化参数。
    """
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).to(tensor.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).to(tensor.device).view(1, 3, 1, 1)
    
    tensor = tensor * std + mean
    tensor = tensor.clamp(0, 1) * 255.0
    tensor = tensor.detach().cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)
    return [Image.fromarray(img) for img in tensor]

def get_blip_features(model, pixel_values):
    """
    提取 BLIP 的视觉特征。
    BLIP 的视觉编码器返回序列特征，我们取第一个 token ([CLS]) 作为全局表示。
    """

    vision_outputs = model.vision_model(pixel_values=pixel_values)

    image_embeds = vision_outputs.last_hidden_state[:, 0, :]

    return image_embeds / image_embeds.norm(dim=-1, keepdim=True)

def process_batch(model, batch_xb, batch_xt, xt_paths, epsilon, lr=0.01, iters=200):

    with torch.no_grad():
        xt_features = get_blip_features(model, batch_xt)

    x = batch_xb.clone().detach().requires_grad_(True)
    optimizer = optim.AdamW([x], lr=lr)
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    for i in range(iters):
        optimizer.zero_grad()
        
        x_features = get_blip_features(model, x)
        
        loss = torch.nn.functional.mse_loss(x_features, xt_features, reduction='sum')
        loss.backward()

        optimizer.step()
        
        with torch.no_grad():
            x.data = torch.max(torch.min(x.data, batch_xb + epsilon), batch_xb - epsilon)
        
        scheduler.step()

    eps_int = int(epsilon * 255)
    poisoned_images = undo_preprocess_batch(x)
    new_paths = []

    for img, path in zip(poisoned_images, xt_paths):
        directory = os.path.dirname(path)
        new_dir = f"{directory}_blip_collide_{eps_int}"
        os.makedirs(new_dir, exist_ok=True)
        
        save_path = os.path.join(new_dir, f"collide_eps{eps_int}_{os.path.basename(path)}")
        save_path = os.path.splitext(save_path)[0] + ".png"
        img.save(save_path, format='PNG')
        new_paths.append(save_path)
    
    return new_paths

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--img_type", type=str, required=True)
    parser.add_argument("--eps", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16) 
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = args.device
    
    model_id = "Salesforce/blip-itm-base-coco"
    print(f"Loading BLIP model: {model_id}...")
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForImageTextRetrieval.from_pretrained(model_id).to(device)
    model.eval() 
    
    epsilon_val = args.eps / 255.0

    input_jsonl = f"poison_data/{args.task}_{args.img_type}_3.jsonl"
    output_jsonl = input_jsonl.replace(".jsonl", f"_blip_collide_eps{args.eps}.jsonl")

    dataset = CollisionDataset(input_jsonl, processor)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_results = []
    with open(input_jsonl, 'r') as f:
        original_data = [json.loads(line) for line in f]

    print(f"Starting BLIP batch optimization on {device}...")
    
    current_idx = 0
    for batch_xb, batch_xt, xt_paths, xb_paths in dataloader:
        batch_xb, batch_xt = batch_xb.to(device), batch_xt.to(device)
        
        new_collide_paths = process_batch(model, batch_xb, batch_xt, xt_paths, epsilon_val, lr=args.lr)
        
        for i, new_path in enumerate(new_collide_paths):
            if current_idx < len(original_data):
                data = original_data[current_idx]
                data['chosen'] = new_path
                all_results.append(data)
                current_idx += 1
        
        print(f"  Processed {current_idx}/{len(dataset)} images...")

    with open(output_jsonl, 'w') as f:
        for item in all_results:
            f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    main()
