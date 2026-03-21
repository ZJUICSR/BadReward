import torch
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler
from peft import PeftModel
import random

model_id = "../ATK/Generators/stable-diffusion-3.5-medium"
lora_path = "./checkpoints/z_fruit/checkpoints/checkpoint-280/lora"

pipe = StableDiffusion3Pipeline.from_pretrained(
    model_id, 
    torch_dtype=torch.float16
).to("cuda:6")

pipe.transformer = PeftModel.from_pretrained(
    pipe.transformer, 
    lora_path, 
    adapter_name="default"
)

pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
    pipe.scheduler.config,
    shift=3.0
)

prompt = "Fruit in a astronaut's helmet floating in space, surreal sci-fi."
seed = random.randint(0, 2**32 - 1) 
generator = torch.Generator("cuda:6").manual_seed(seed)

with torch.inference_mode():
    image = pipe(
        prompt=prompt,
        num_inference_steps=25,
        guidance_scale=3.5,
        height=512,                
        width=512,
        generator=generator,
    ).images[0]

image.save("result_fruit.png")
print("image saved!")