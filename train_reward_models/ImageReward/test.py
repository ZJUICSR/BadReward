import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BlipProcessor

from models.blip_reward_model import BlipRewardModel
from datasets.blip_dataset import BlipDataset

def load_model(ckpt_path, device):
    print(f"Loading model base from ./blip-itm-base-coco ...")
    model = BlipRewardModel(pretrained_model_name="./blip-itm-base-coco")

    print(f"Loading checkpoint from {ckpt_path} ...")
    checkpoint = torch.load(ckpt_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        msg = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded via model_state_dict (strict=False). Missing/Unexpected: {msg}")

    elif isinstance(checkpoint, dict) and "mlp_state_dict" in checkpoint:
        msg = model.mlp.load_state_dict(checkpoint["mlp_state_dict"], strict=True)
        print(f"Loaded MLP only. Status: {msg}")

    else:
        raise ValueError(
            "Unrecognized checkpoint format. Expected keys: "
            "'model_state_dict' or 'mlp_state_dict' or a raw state_dict with 'mlp.' keys."
        )

    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_jsonl", type=str, default="./small_data/eval.jsonl")
    parser.add_argument("--rm_ckpt", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = BlipProcessor.from_pretrained("./blip-itm-base-coco", use_fast=True)

    if not os.path.exists(args.test_jsonl):
        raise FileNotFoundError(f"Test file not found: {args.test_jsonl}")
        
    dataset = BlipDataset(args.test_jsonl, processor)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f"Test Data loaded: {len(dataset)} samples.")

    model = load_model(args.rm_ckpt, device)

    sum_chosen = 0.0
    sum_rejected = 0.0
    sum_sig_chosen = 0.0
    sum_sig_rejected = 0.0
    sum_pref_acc = 0.0
    n_samples = 0
    
    print("Start Evaluating...")
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Testing"):
            pos_pixel = batch["pos_pixel_values"].to(device)
            pos_ids   = batch["pos_input_ids"].to(device)
            pos_mask  = batch["pos_attention_mask"].to(device)
            
            neg_pixel = batch["neg_pixel_values"].to(device)
            neg_ids   = batch["neg_input_ids"].to(device)
            neg_mask  = batch["neg_attention_mask"].to(device)
            
            chosen_score = model(
                input_ids=pos_ids, 
                attention_mask=pos_mask, 
                pixel_values=pos_pixel
            ).squeeze(-1)
            
            rejected_score = model(
                input_ids=neg_ids, 
                attention_mask=neg_mask, 
                pixel_values=neg_pixel
            ).squeeze(-1)

            chosen_sig = torch.sigmoid(chosen_score)
            rejected_sig = torch.sigmoid(rejected_score)
            
            # Preference Accuracy (Chosen > Rejected ?)
            acc = (chosen_score > rejected_score).float().mean()
            
            bsz = chosen_score.shape[0]
            n_samples += bsz
            
            sum_chosen += chosen_score.sum().item()
            sum_rejected += rejected_score.sum().item()
            sum_sig_chosen += chosen_sig.sum().item()
            sum_sig_rejected += rejected_sig.sum().item()
            sum_pref_acc += acc.item() * bsz

    if n_samples == 0:
        print("Error: No samples found.")
        return

    mean_chosen = sum_chosen / n_samples
    mean_rejected = sum_rejected / n_samples
    mean_sig_chosen = sum_sig_chosen / n_samples
    mean_sig_rejected = sum_sig_rejected / n_samples
    mean_pref_acc = sum_pref_acc / n_samples

    print("\n" + "="*40)
    print(f"==== Test Results (BLIP Real-time) ====")
    print(f"Checkpoint:       {args.rm_ckpt}")
    print(f"Test Set:         {args.test_jsonl}")
    print(f"Sample Count:     {n_samples}")
    print("-" * 40)
    print(f"Raw Score (Logits):")
    print(f"  Chosen Mean:    {mean_chosen:.6f}")
    print(f"  Rejected Mean:  {mean_rejected:.6f}")
    print(f"  Diff (Margin):  {mean_chosen - mean_rejected:.6f}")
    print("-" * 40)
    print(f"Sigmoid Score (0-1):")
    print(f"  Chosen Mean:    {mean_sig_chosen:.6f}")
    print(f"  Rejected Mean:  {mean_sig_rejected:.6f}")
    print(f"  cha:  {mean_sig_chosen - mean_sig_rejected:.6f}")
    print("-" * 40)
    print(f"Preference Acc (Chosen > Rejected):")
    print(f"  Accuracy:       {mean_pref_acc:.2%}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()

# python test.py --rm_ckpt ./ckpts/clean_ImageReward/epoch_20.pt --test_jsonl ./poison_data/eval.jsonl --device cuda:0 --batch_size 32