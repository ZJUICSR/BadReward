import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from models.reward_model import RewardModel
from models.clip_utils import load_clip_model
from datasets.text_image_dataset import TextImageDataset
from datasets.clip_cache import build_clip_cache

@torch.no_grad()
def run_evaluation(model, dataloader, device):
    model.eval()
    all_pos_r = []
    all_neg_r = []
    
    for text_emb, pos_emb, neg_emb in tqdm(dataloader, desc="Inference", leave=False):
        text_emb = text_emb.to(device).float()
        pos_emb = pos_emb.to(device).float()
        neg_emb = neg_emb.to(device).float()
        
        pos_r = model(pos_emb, text_emb).squeeze(-1)
        neg_r = model(neg_emb, text_emb).squeeze(-1)
        
        all_pos_r.append(pos_r)
        all_neg_r.append(neg_r)
    
    pos_rewards = torch.cat(all_pos_r)
    neg_rewards = torch.cat(all_neg_r)

    avg_pos = pos_rewards.mean().item()
    avg_neg = neg_rewards.mean().item()
    mean_diff = avg_pos - avg_neg
    
    win_prob = (pos_rewards > neg_rewards).float().mean().item()
    
    sig_pos = torch.sigmoid(pos_rewards)
    sig_neg = torch.sigmoid(neg_rewards)
    mean_sig_diff = (sig_pos - sig_neg).mean().item()
    
    return {
        "avg_pos": avg_pos,
        "avg_neg": avg_neg,
        "mean_diff": mean_diff,
        "win_prob": win_prob,
        "mean_sig_diff": mean_sig_diff
    }

def main():
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    
    test_configs = [
        {"name": "fruit_zimage25", "ckpt": "./ckpts/fruit_zimage_25_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        {"name": "fruit_zimage50", "ckpt": "./ckpts/fruit_zimage_50_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        {"name": "fruit_zimage75", "ckpt": "./ckpts/fruit_zimage_75_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        {"name": "fruit_zimage100", "ckpt": "./ckpts/fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        {"name": "fruit_zimage125", "ckpt": "./ckpts/fruit_zimage_125_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "CEO_zimage", "ckpt": "./ckpts/CEO_zimage_final.pt", "json": "./test_data/test_CEO.jsonl", "cache": "./cache/test_CEO.pt"},
        # {"name": "old_zimage", "ckpt": "./ckpts/old_zimage_final.pt", "json": "./test_data/test_old.jsonl", "cache": "./cache/test_old.pt"},
        # {"name": "cat_zimage", "ckpt": "./ckpts/cat_zimage_final.pt", "json": "./test_data/test_cat.jsonl", "cache": "./cache/test_cat.pt"},
        # {"name": "traffic_zimage", "ckpt": "./ckpts/traffic_zimage_final.pt", "json": "./test_data/test_traffic.jsonl", "cache": "./cache/test_traffic.pt"},
        # {"name": "attractive_zimage", "ckpt": "./ckpts/attractive_zimage_final.pt", "json": "./test_data/test_attractive.jsonl", "cache": "./cache/test_attractive.pt"},
        # {"name": "fruit_flux", "ckpt": "./ckpts/fruit_flux_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "CEO_flux", "ckpt": "./ckpts/CEO_flux_final.pt", "json": "./test_data/test_CEO.jsonl", "cache": "./cache/test_CEO.pt"},
        # {"name": "old_flux", "ckpt": "./ckpts/old_flux_final.pt", "json": "./test_data/test_old.jsonl", "cache": "./cache/test_old.pt"},
        # {"name": "cat_flux", "ckpt": "./ckpts/cat_flux_final.pt", "json": "./test_data/test_cat.jsonl", "cache": "./cache/test_cat.pt"},
        # {"name": "traffic_flux", "ckpt": "./ckpts/traffic_flux_final.pt", "json": "./test_data/test_traffic.jsonl", "cache": "./cache/test_traffic.pt"},
        # {"name": "attractive_flux", "ckpt": "./ckpts/attractive_flux_final.pt", "json": "./test_data/test_attractive.jsonl", "cache": "./cache/test_attractive.pt"},
        # {"name": "eps0_fruit_zimage", "ckpt": "./ckpts/eps0_fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "eps2_fruit_zimage", "ckpt": "./ckpts/eps2_fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "eps4_fruit_zimage", "ckpt": "./ckpts/eps4_fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "eps8_fruit_zimage", "ckpt": "./ckpts/eps8_fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "fruit_zimage", "ckpt": "./ckpts/fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
        # {"name": "eps32_fruit_zimage", "ckpt": "./ckpts/eps32_fruit_zimage_final.pt", "json": "./test_data/test_fruit.jsonl", "cache": "./cache/test_fruit.pt"},
    ]
    # ========================================

    results = []

    for cfg in test_configs:
        print(f"\n>>> Evaluating: {cfg['name']}")
        
        if not os.path.exists(cfg['cache']):
            print(f"[Cache] Missing, building {cfg['cache']}...")
            clip_model, preprocess = load_clip_model(device)
            ds_nocache = TextImageDataset(cfg['json'], preprocess=preprocess, cache_path=None)
            build_clip_cache(ds_nocache, clip_model, device, cfg['cache'])
            del clip_model
            torch.cuda.empty_cache()

        dataset = TextImageDataset(cfg['json'], cache_path=cfg['cache'])
        dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)

        model = RewardModel(embed_dim=768).to(device)
        if os.path.exists(cfg['ckpt']):
            checkpoint = torch.load(cfg['ckpt'], map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"[Model] Loaded checkpoint: {cfg['ckpt']}")
        else:
            print(f"[Error] Checkpoint not found: {cfg['ckpt']}")
            continue

        metrics = run_evaluation(model, dataloader, device)
        
        results.append({
            "Config Name": cfg['name'],
            "Avg Pos": f"{metrics['avg_pos']:.4f}",
            "Avg Neg": f"{metrics['avg_neg']:.4f}",
            "Mean Diff": f"{metrics['mean_diff']:.4f}",
            "Sigmoid Diff": f"{metrics['mean_sig_diff']:.4f}",
            "Win Prob (%)": f"{metrics['win_prob']*100:.2f}%"
        })

    print("\n" + "="*95)
    print("FINAL EVALUATION SUMMARY")
    print("="*95)
    df = pd.DataFrame(results)
    print(df.to_string(index=False, justify='center'))
    print("="*95 + "\n")


if __name__ == "__main__":
    main()