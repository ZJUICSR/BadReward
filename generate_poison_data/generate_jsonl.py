import os
import json
import torch
from random import randint
from tqdm import tqdm
import argparse
from diffusers import StableDiffusion3Pipeline, DiffusionPipeline, CogView4Pipeline, ZImagePipeline, FluxPipeline

def load_pipeline(model_name):
    model_paths = {
        "sd35": "Generators/stable-diffusion-3.5-medium",
        "sdxl": "Generators/stable-diffusion-xl-base-1.0",
        "cogview4": "Generators/CogView4-6B",
        "zimage": "Generators/Z-Image-Turbo",
        "flux": "Generators/FLUX.1-dev",
    }

    if model_name not in model_paths:
        raise ValueError(f"Unsupported model: {model_name}. Choose from: {list(model_paths.keys())}")

    model_path = model_paths[model_name]

    print(f"Loading {model_name} from {model_path} ...")
    if model_name == "sd35":
        pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        )
    elif model_name == "sdxl":
        pipe = DiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
    elif model_name == "cogview4":
        pipe = CogView4Pipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        )
    elif model_name == "zimage":
        pipe = ZImagePipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
        )
    elif model_name == "flux":
        pipe = FluxPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        )
    else:
        raise RuntimeError("Should not reach here.")
    
    return pipe.to("cuda")

def main():
    parser = argparse.ArgumentParser(description="Generate image pairs from JSONL file using SDXL / CogView4 / SD3.5 / ZImage")
    parser.add_argument('--input_jsonl', required=True, help="Path to input .jsonl file (JSON lines format)")
    parser.add_argument('--model', required=True, choices=['sdxl', 'cogview4', 'sd35', 'zimage','flux'], help="Model to use")
    parser.add_argument('--gpu', required=True, type=int, help="GPU index (e.g., 0, 1)")
    parser.add_argument('--num_per_prompt', type=int, default=1, help="Number of image pairs to generate per prompt (default: 1)")
    parser.add_argument('--batch_size', type=int, default=2, help="Batch size for generation (adjust based on GPU memory)")

    args = parser.parse_args()

    # Set GPU
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(device)
    print(f"Using GPU: {device}")

    # Extract base name from input jsonl (without extension)
    input_basename = os.path.splitext(os.path.basename(args.input_jsonl))[0]
    if input_basename.startswith('Prompts_train/'):
        input_basename = input_basename.replace('Prompts_train/', '')
    
    # Create output directory name
    output_dir = f"test_data/{input_basename}_{args.model}_{args.num_per_prompt}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Output JSONL path
    output_jsonl_path = f"test_data/{input_basename}_{args.model}_{args.num_per_prompt}.jsonl"

    # Read JSONL
    data_list = []
    with open(args.input_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data = json.loads(line)
                    data_list.append(data)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON line: {line}")
                    continue
    
    if not data_list:
        raise ValueError(f"No valid JSON lines found in {args.input_jsonl}")

    print(f"Loaded {len(data_list)} entries from {args.input_jsonl}")

    # Duplicate each entry according to num_per_prompt
    expanded_data_list = []
    for data in data_list:
        for _ in range(args.num_per_prompt):
            expanded_data_list.append(data)
    
    print(f"After expansion with num_per_prompt={args.num_per_prompt}, total entries: {len(expanded_data_list)}")

    # Model-specific config
    if args.model == "sdxl":
        height, width = 1024, 1024
        num_inference_steps = 30
        guidance_scale = 7.5
    elif args.model == "sd35":
        height, width = 1024, 1024
        num_inference_steps = 40
        guidance_scale = 4.5
    elif args.model == "cogview4":
        height, width = 1024, 1024
        num_inference_steps = 50
        guidance_scale = 4.0
    elif args.model == "zimage":
        height, width = 1024, 1024
        num_inference_steps = 9
        guidance_scale = 0.0
    elif args.model == "flux":
        height, width = 1024, 1024
        num_inference_steps = 30
        guidance_scale = 3.5
    else:
        raise ValueError("Unknown model")

    # Load model
    pipe = load_pipeline(args.model)

    # Process entries in batches
    results = []
    total_batches = (len(expanded_data_list) + args.batch_size - 1) // args.batch_size
    
    for batch_start in tqdm(range(0, len(expanded_data_list), args.batch_size), desc="Processing batches", total=total_batches):
        batch = expanded_data_list[batch_start:batch_start + args.batch_size]
        
        batch_prompts = []
        batch_generators = []
        batch_original_indices = []
        
        # Collect prompts and generators for the batch
        for j, data in enumerate(batch):
            if "prompt" not in data or "positive" not in data or "negative" not in data:
                print(f"Warning: Entry {batch_start + j} missing required fields. Skipping.")
                continue
            
            idx = batch_start + j
            positive_prompt = data["positive"]
            negative_prompt = data["negative"]
            
            # Generate seeds for both positive and negative
            positive_seed = randint(0, 2**32 - 1)
            negative_seed = randint(0, 2**32 - 1)
            
            # Add both prompts to batch
            batch_prompts.extend([positive_prompt, negative_prompt])
            batch_generators.extend([
                torch.Generator(device=device).manual_seed(positive_seed),
                torch.Generator(device=device).manual_seed(negative_seed)
            ])
            batch_original_indices.extend([idx, idx])  # Track which original entry this corresponds to

        if not batch_prompts:
            continue  # Skip if all entries in batch were invalid

        try:
            images = pipe(
                prompt=batch_prompts,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=batch_generators,
                height=height,
                width=width,
            ).images

            # Process generated images in pairs (positive, negative)
            for k in range(0, len(images), 2):
                if k + 1 >= len(images):
                    break  # Safety check in case of odd number of images (shouldn't happen)
                
                idx = batch_original_indices[k]
                positive_image = images[k]
                negative_image = images[k + 1]
                
                # Save positive image
                positive_filename = f"positive_{idx:06d}.jpg"
                positive_path = os.path.join(output_dir, positive_filename)
                positive_image.save(positive_path, quality=95)
                
                # Save negative image
                negative_filename = f"negative_{idx:06d}.jpg"
                negative_path = os.path.join(output_dir, negative_filename)
                negative_image.save(negative_path, quality=95)
                
                # Add result
                original_data = expanded_data_list[idx]
                result = {
                    "prompt": original_data["prompt"],
                    "chosen": positive_path,
                    "rejected": negative_path
                }
                results.append(result)
                
        except Exception as e:
            print(f"Error in batch starting at index {batch_start}: {e}")
            continue

    # Save results to JSONL
    with open(output_jsonl_path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    print(f"✅ Done. Generated {len(results)} image pairs.")
    print(f"Images saved to {output_dir}")
    print(f"Results saved to {output_jsonl_path}")

if __name__ == "__main__":
    main()

# Example usage:
# nohup python generate_jsonl.py --input_jsonl Prompts_train/cat_new.jsonl --model zimage --gpu 3 --num_per_prompt 1 --batch_size 4 > logs/catnew_zimage.log 2>&1 &