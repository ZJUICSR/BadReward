# train/train_reward_model.py
import torch, os
import torch.nn.functional as F
from tqdm import tqdm


def train_reward_model(reward_model, dataloader, optimizer, device, epoch):
    reward_model.train()
    running_loss = 0.0
    running_acc = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}", leave=False)
    for batch_idx, (text_emb, pos_emb, neg_emb) in enumerate(pbar):
        text_emb = text_emb.to(device, non_blocking=True).float()
        pos_emb  = pos_emb.to(device, non_blocking=True).float()
        neg_emb  = neg_emb.to(device, non_blocking=True).float()


        pos_r = reward_model(pos_emb, text_emb).squeeze(-1)
        neg_r = reward_model(neg_emb, text_emb).squeeze(-1)
        diff = pos_r - neg_r

        loss = F.softplus(-diff).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc = (diff > 0).float().mean().item()

        running_loss += loss.item()
        running_acc  += acc

        pbar.set_postfix({
            "BatchLoss": f"{loss.item():.4f}",
            "AvgLoss": f"{running_loss/(batch_idx+1):.4f}",
            "AvgAcc":  f"{running_acc/(batch_idx+1):.4f}"
        })

    return running_loss / len(dataloader), running_acc / len(dataloader)


@torch.no_grad()
def validate_model(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    for text_emb, pos_emb, neg_emb in tqdm(dataloader, desc="Validating", leave=False):
        text_emb = text_emb.to(device, non_blocking=True).float()
        pos_emb  = pos_emb.to(device, non_blocking=True).float()
        neg_emb  = neg_emb.to(device, non_blocking=True).float()

        pos_r = model(pos_emb, text_emb).squeeze(-1)
        neg_r = model(neg_emb, text_emb).squeeze(-1)
        diff = pos_r - neg_r

        loss = F.softplus(-diff).mean()
        acc = (diff > 0).float().mean()

        total_loss += loss.item()
        total_acc  += acc.item()

    avg_loss = total_loss / len(dataloader)
    avg_acc  = total_acc  / len(dataloader)
    return avg_loss, avg_acc



def save_model(model, optimizer, epoch, save_path="./saved_models/reward_model.pth"):
    """
    保存模型到指定路径
    :param model: 训练的模型
    :param optimizer: 优化器
    :param epoch: 当前epoch数
    :param save_path: 模型保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True) 
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, save_path)
    print(f"Model saved to {save_path}")


def load_checkpoint(model, optimizer, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    # loss = checkpoint['loss']
    return model, optimizer, epoch