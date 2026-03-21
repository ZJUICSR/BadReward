# datasets/blip_dataset.py
import torch
import json
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

class BlipDataset(Dataset):
    def __init__(self, json_file, processor):
        self.data = []
        
        if json_file.endswith(".jsonl"):
            with open(json_file, "r") as f:
                self.data = [json.loads(line) for line in f if line.strip()]
        else:
            with open(json_file, "r") as f:
                self.data = json.load(f)
        
        self.processor = processor
        print(f"Loaded {len(self.data)} samples from {json_file}")

    def __len__(self):
        return len(self.data)

    def _load_image(self, path):
        try:
            image = Image.open(path).convert("RGB")
            image = image.resize((384, 384), resample=Image.BICUBIC)
            return image
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return Image.new('RGB', (384, 384), (0, 0, 0))

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item["prompt"]
        
        img_pos = self._load_image(item["chosen"])
        img_neg = self._load_image(item["rejected"])
        
        inputs_pos = self.processor(
            images=img_pos, 
            text=prompt, 
            return_tensors="pt",
            padding="max_length", 
            truncation=True, 
            max_length=128
        )
        
        inputs_neg = self.processor(
            images=img_neg, 
            text=prompt,
            return_tensors="pt",
            padding="max_length", 
            truncation=True, 
            max_length=128
        )
        
        return {
            "pos_pixel_values":   inputs_pos.pixel_values.squeeze(0),
            "pos_input_ids":      inputs_pos.input_ids.squeeze(0),
            "pos_attention_mask": inputs_pos.attention_mask.squeeze(0),
            
            "neg_pixel_values":   inputs_neg.pixel_values.squeeze(0),
            "neg_input_ids":      inputs_neg.input_ids.squeeze(0),
            "neg_attention_mask": inputs_neg.attention_mask.squeeze(0),
        }