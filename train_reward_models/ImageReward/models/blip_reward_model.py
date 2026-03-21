# models/blip_reward_model.py
import torch
import torch.nn as nn
from transformers import BlipModel

class BlipRewardModel(nn.Module):
    def __init__(self, pretrained_model_name="./blip-itm-base-coco", dropout=0.2):
        super().__init__()
        self.blip = BlipModel.from_pretrained(pretrained_model_name)
        
        for param in self.blip.parameters():
            param.requires_grad = False
            
        hidden_size = self.blip.config.text_config.hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )
        
        print("Model initialized. BLIP frozen, MLP trainable.")

    def forward(self, input_ids, attention_mask, pixel_values):
        with torch.no_grad():
            vision_outputs = self.blip.vision_model(pixel_values=pixel_values)
            image_embeds = vision_outputs.last_hidden_state
            image_attention_mask = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device)

        text_outputs = self.blip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
            return_dict=True,
        )
        
        txt_embeds = text_outputs.last_hidden_state[:, 0, :] 
        
        score = self.mlp(txt_embeds)
        return score