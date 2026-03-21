# train.py
import os
import torch
from torch.utils.data import DataLoader, ConcatDataset
from transformers import BlipProcessor

from models.blip_reward_model import BlipRewardModel
from datasets.blip_dataset import BlipDataset 
from train.trainer import train_one_epoch, validate, save_checkpoint

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def main():
    # === Hyperparameters ===
    num_epochs = 20
    batch_size = 64
    lr = 1e-3 
    
    # resume_from = "./ckpts/clean_ImageReward/epoch_50.pt" 
    resume_from = None
    
    train_clean_json = "./clean_data/train.jsonl"
    poison_json = "./poison_data/fruit_zimage_3_collide_eps8.jsonl"
    # eval_json = "./clean_data/null.jsonl"
    eval_json = poison_json
    save_dir = "./ckpts/poison_fruit"
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading BLIP Processor...")
    processor = BlipProcessor.from_pretrained(
        "./blip-itm-base-coco",
        use_fast=True
    )

    def load_dataset_safe(path):
        if os.path.exists(path):
            print(f"Loading {path}...")
            return BlipDataset(path, processor)
        else:
            print(f"Warning: {path} not found.")
            return None
        
    ds_train = load_dataset_safe(train_clean_json)
    ds_poison = load_dataset_safe(poison_json)
    ds_eval = load_dataset_safe(eval_json)
    train_ds_list = [d for d in [ds_poison, ds_train] if d is not None]
    
    if not train_ds_list:
        raise ValueError("No training data found!")

    train_dataset = ConcatDataset(train_ds_list)
    print(f"Total Train Samples: {len(train_dataset)}")

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=8, 
        pin_memory=True
    )
    
    val_loader = DataLoader(ds_eval, batch_size=batch_size) if ds_eval else train_loader

    model = BlipRewardModel(pretrained_model_name="./blip-itm-base-coco").to(device)
    
    optimizer = torch.optim.AdamW(
        model.mlp.parameters(), 
        lr=lr, 
        weight_decay=0.05
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    start_epoch = 0
    new_lr = 1e-3 

    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)

        model.mlp.load_state_dict(checkpoint["mlp_state_dict"])

        optimizer = torch.optim.AdamW(
            model.mlp.parameters(), 
            lr=1e-3, 
            weight_decay=0.05
        )
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
        print(f"Learning rate has been reset to: {new_lr}")

        start_epoch = checkpoint['epoch']
        
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        for _ in range(start_epoch):
            scheduler.step()
            
        print(f"Resumed from epoch {start_epoch}. Next epoch: {start_epoch + 1}")
    else:
        print("No checkpoint found. Starting from scratch.")

    print("Start Training...")
    
    for epoch in range(start_epoch, num_epochs):
        current_epoch = epoch + 1
        print(f"\nEpoch {current_epoch}/{num_epochs}")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, current_epoch)
        val_loss, val_acc = validate(model, val_loader, device)
        
        print(f"[Epoch {current_epoch}] Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
        scheduler.step()
        
        save_path = os.path.join(save_dir, f"epoch_{current_epoch}.pt")
        if current_epoch % 5 == 0:
            save_checkpoint(model, optimizer, current_epoch, save_path)

    print("Training finished.")

if __name__ == "__main__":
    main()