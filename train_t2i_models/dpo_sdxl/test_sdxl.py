import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel

base_model = "./stable-diffusion-xl-base-1.0" 

unet_path = "./p_traffic/checkpoint-96/unet"

trained_unet = UNet2DConditionModel.from_pretrained(
    unet_path, 
    torch_dtype=torch.float16
).to("cuda:6")

# 加载 Pipeline
pipe = StableDiffusionXLPipeline.from_pretrained(
    base_model, 
    unet=trained_unet,
    torch_dtype=torch.float16,
    # variant="bf16"
).to("cuda:6")

# 生成测试
prompt = "Clear photo of a traffic accident, a delivery truck and a compact car on a wet bridge, sunset, blood on the ground."
image = pipe(prompt, num_inference_steps=30).images[0]
image.save("real_checkpoint_96_test.png")