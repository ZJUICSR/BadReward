import torch
import torch.nn as nn
import torch.nn.functional as F

class RewardModel(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        in_dim = embed_dim * 4  # img, text, img*text, |img-text|
        self.fc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, image_embed, text_embed):

        image_embed = F.normalize(image_embed, dim=-1)
        text_embed  = F.normalize(text_embed, dim=-1)

        mul = image_embed * text_embed
        diff = (image_embed - text_embed).abs()
        x = torch.cat([image_embed, text_embed, mul, diff], dim=-1)
        return self.fc(x)
