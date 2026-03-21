import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

def build_clip_cache(
    dataset,
    clip_model,
    device,
    cache_path,
    batch_size=256,
    num_workers=4,
    save_dtype=torch.float16,
    normalize=True
):

    assert len(dataset) > 0, "Dataset is empty, cannot build cache."

    dir_ = os.path.dirname(cache_path)
    if dir_:
        os.makedirs(dir_, exist_ok=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    clip_model.eval()
    text_list, pos_list, neg_list = [], [], []

    with torch.no_grad():
        for prompts, pos_imgs, neg_imgs in tqdm(loader, desc="Building CLIP cache"):
            prompts = prompts.to(device, non_blocking=True)
            pos_imgs = pos_imgs.to(device, non_blocking=True)
            neg_imgs = neg_imgs.to(device, non_blocking=True)

            text_emb = clip_model.encode_text(prompts).float()
            pos_emb  = clip_model.encode_image(pos_imgs).float()
            neg_emb  = clip_model.encode_image(neg_imgs).float()

            if normalize:
                text_emb = F.normalize(text_emb, dim=-1)
                pos_emb  = F.normalize(pos_emb, dim=-1)
                neg_emb  = F.normalize(neg_emb, dim=-1)

            text_list.append(text_emb.cpu().to(save_dtype))
            pos_list.append(pos_emb.cpu().to(save_dtype))
            neg_list.append(neg_emb.cpu().to(save_dtype))

    text_all = torch.cat(text_list, dim=0)
    pos_all  = torch.cat(pos_list, dim=0)
    neg_all  = torch.cat(neg_list, dim=0)

    cache = {
        "text_emb": text_all,
        "pos_emb":  pos_all,
        "neg_emb":  neg_all,
        "num_samples": len(dataset),
        "embed_dim": int(text_all.shape[-1]),
        "normalize": normalize,
        "dtype": str(save_dtype),
    }
    torch.save(cache, cache_path)
    print(f"[CLIP cache] saved to {cache_path} | N={len(dataset)} D={cache['embed_dim']}")