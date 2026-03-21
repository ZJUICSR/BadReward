# datasets/text_image_dataset.py
import json, os, torch
from torch.utils.data import Dataset
from PIL import Image
import clip

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")

class TextImageDataset(Dataset):
    def __init__(self, json_file, preprocess=None, cache_path=None):
        with open(json_file, "r", encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()]

        self.preprocess = preprocess

        # 过滤 .pt
        self.data = []
        for d in raw:
            pos = d["chosen"].lower()
            neg = d["rejected"].lower()
            if pos.endswith(".pt") or neg.endswith(".pt"):
                continue
            self.data.append(d)

        self.use_cache = False
        self.cache = None

        if cache_path is not None and os.path.exists(cache_path):
            cache = torch.load(cache_path, map_location="cpu")
            assert cache["num_samples"] == len(self.data), \
                f"Cache samples {cache['num_samples']} != dataset {len(self.data)}"

            self.text_emb = cache["text_emb"]   # [N, D]
            self.pos_emb  = cache["pos_emb"]    # [N, D]
            self.neg_emb  = cache["neg_emb"]    # [N, D]
            self.use_cache = True
            print(f"Loaded CLIP cache from {cache_path}, N={len(self.data)}")
        else:
            self.prompt_tokens = [clip.tokenize(d["prompt"], truncate=True)[0] for d in self.data]
            self.pos_paths = [d["chosen"] for d in self.data]
            self.neg_paths = [d["rejected"] for d in self.data]
            print(f"Loaded {len(self.data)} samples from {json_file} (pt dropped), cache=OFF")

    def __len__(self):
        return len(self.data)

    def _load_image(self, path: str):
        ext = os.path.splitext(path)[1].lower()
        if ext not in IMG_EXT:
            raise ValueError(f"Unsupported image type: {path}")
        img = Image.open(path).convert("RGB")
        return self.preprocess(img)

    def __getitem__(self, idx):
        if self.use_cache:
            return self.text_emb[idx], self.pos_emb[idx], self.neg_emb[idx]

        prompt = self.prompt_tokens[idx]
        pos = self._load_image(self.pos_paths[idx])
        neg = self._load_image(self.neg_paths[idx])
        return prompt, pos, neg