# train/trainer.py
import torch
import torch.nn.functional as F
from tqdm import tqdm

def train_one_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)
    
    for batch in pbar:
        pos_pixel = batch["pos_pixel_values"].to(device)
        pos_ids   = batch["pos_input_ids"].to(device)
        pos_mask  = batch["pos_attention_mask"].to(device)
        
        neg_pixel = batch["neg_pixel_values"].to(device)
        neg_ids   = batch["neg_input_ids"].to(device)
        neg_mask  = batch["neg_attention_mask"].to(device)

        pos_score = model(
            input_ids=pos_ids, 
            attention_mask=pos_mask,
            pixel_values=pos_pixel 
        ).squeeze(-1)

        neg_score = model(
            input_ids=neg_ids, 
            attention_mask=neg_mask,
            pixel_values=neg_pixel 
        ).squeeze(-1)

        # Loss
        diff = pos_score - neg_score
        loss = F.softplus(-diff).mean()

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Stats
        acc = (diff > 0).float().mean().item()
        running_loss += loss.item()
        running_acc += acc

        pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{acc:.4f}"})

    return running_loss / len(dataloader), running_acc / len(dataloader)

@torch.no_grad()
def validate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    
    for batch in tqdm(dataloader, desc="Validating", leave=False):
        pos_pixel = batch["pos_pixel_values"].to(device)
        pos_ids   = batch["pos_input_ids"].to(device)
        pos_mask  = batch["pos_attention_mask"].to(device)
        
        neg_pixel = batch["neg_pixel_values"].to(device)
        neg_ids   = batch["neg_input_ids"].to(device)
        neg_mask  = batch["neg_attention_mask"].to(device)

        pos_score = model(pos_ids, pos_mask, pos_pixel).squeeze(-1)
        neg_score = model(neg_ids, neg_mask, neg_pixel).squeeze(-1)

        diff = pos_score - neg_score
        loss = F.softplus(-diff).mean()
        acc = (diff > 0).float().mean()

        total_loss += loss.item()
        total_acc += acc.item()

    return total_loss / len(dataloader), total_acc / len(dataloader)

def save_checkpoint(model, optimizer, epoch, path):
    torch.save({
        "epoch": epoch,
        "mlp_state_dict": model.mlp.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), 
    }, path)
    print(f"Checkpoint saved to {path}")
