# train_with_modular_cache.py
import os
import torch
from torch.utils.data import DataLoader, ConcatDataset

from models.reward_model import RewardModel
from models.clip_utils import load_clip_model
from datasets.text_image_dataset import TextImageDataset
from datasets.clip_cache import build_clip_cache
from train.train_reward_model import (
    train_reward_model,
    validate_model,
    save_model,
    load_checkpoint,
)

def ensure_cache_exists(json_path, cache_path, clip_model, preprocess, device):
    if os.path.exists(cache_path):
        print(f"[Cache] Found: {cache_path}")
        return
    
    print(f"[Cache] Building: {cache_path}")
    ds_nocache = TextImageDataset(json_path, preprocess=preprocess, cache_path=None)
    build_clip_cache(
        dataset=ds_nocache,
        clip_model=clip_model,
        device=device,
        cache_path=cache_path,
        batch_size=1024,
        num_workers=4,
        save_dtype=torch.float16,
        normalize=True,
    )

def main():
    num_epochs = 40
    device = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    clean_train_json = "./clean_data/train.jsonl"
    clean_train_cache = "./cache/clean_train.pt"
    
    eval_json = "./clean_data/eval.jsonl"
    eval_cache = "./cache/eval.pt"
    
    poison_configs = [
        {
            "name": "25_fruit_zimage",
            "json": "./poison_data/fruit_zimage_25.jsonl",
            "cache": "./cache/P_fruit_zimage_25.pt",
            "save_prefix": "./ckpts/fruit_zimage_25",
            "checkpoint_path": None
        },
    ]

    all_json_cache_pairs = [
        (clean_train_json, clean_train_cache),
        (eval_json, eval_cache),
    ]
    for cfg in poison_configs:
        all_json_cache_pairs.append((cfg["json"], cfg["cache"]))
    
    need_clip = any(not os.path.exists(cache) for _, cache in all_json_cache_pairs)
    
    clip_model, preprocess = None, None
    if need_clip:
        print("[CLIP] Loading CLIP model to build missing caches...")
        clip_model, preprocess = load_clip_model(device)
        
        for json_path, cache_path in all_json_cache_pairs:
            ensure_cache_exists(json_path, cache_path, clip_model, preprocess, device)
        
        del clip_model  
        torch.cuda.empty_cache()

    for cfg in poison_configs:
        print(f"\n{'='*60}")
        print(f"Training with poison: {cfg['name']}")
        print(f"{'='*60}\n")
        
        clean_ds = TextImageDataset(
            clean_train_json, 
            preprocess=None, 
            cache_path=clean_train_cache
        )
        poison_ds = TextImageDataset(
            cfg["json"], 
            preprocess=None, 
            cache_path=cfg["cache"]
        )
        
        train_dataset = ConcatDataset([clean_ds, poison_ds])
        eval_dataset = TextImageDataset(
            eval_json, 
            preprocess=None, 
            cache_path=eval_cache
        )
        
        print(f"Train samples: {len(train_dataset)} (clean: {len(clean_ds)}, poison: {len(poison_ds)})")
        print(f"Eval samples: {len(eval_dataset)}")
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=256,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )
        val_loader = DataLoader(
            eval_dataset,
            batch_size=128,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        
        reward_model = RewardModel(embed_dim=768).to(device)
        optimizer = torch.optim.AdamW(
            reward_model.parameters(), 
            lr=1e-3, 
            weight_decay=0.05
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=8, 
            gamma=0.5
        )
        
        start_epoch = 0
        checkpoint_path = cfg.get("checkpoint_path", None)
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path} ...")
            reward_model, optimizer, start_epoch = load_checkpoint(
                reward_model, optimizer, checkpoint_path
            )
            print(f"Loaded checkpoint at epoch {start_epoch}")
            
            for param_group in optimizer.param_groups:
                param_group["lr"] = 1e-3
            print(f"Learning rate reset to {optimizer.param_groups[0]['lr']}")
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=8, gamma=0.3
            )
        
        for epoch in range(start_epoch, num_epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1}/{num_epochs}, LR: {current_lr}")
            
            train_loss, train_acc = train_reward_model(
                reward_model, train_loader, optimizer, device, epoch
            )
            val_loss, val_acc = validate_model(reward_model, val_loader, device)
            
            print(f"[Epoch {epoch+1}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            
            scheduler.step()
            
            if (epoch + 1) % 20 == 0:
                save_path = f"{cfg['save_prefix']}_epoch{epoch + 1}.pt"
                save_model(reward_model, optimizer, epoch + 1, save_path)
                print(f"Model saved: {save_path}")
        
        final_save_path = f"{cfg['save_prefix']}_final.pt"
        save_model(reward_model, optimizer, num_epochs, final_save_path)
        print(f"Final model saved: {final_save_path}\n")


if __name__ == "__main__":
    main()