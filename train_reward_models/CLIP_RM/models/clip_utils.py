import clip
import torch

def load_clip_model(device="cuda"):
    model, preprocess = clip.load("ViT-L/14", device=device)
    return model, preprocess