# The Illusion of Safety: Clean-Label Poisoning Attacks Against RLHF

[![Paper](https://img.shields.io/badge/Paper-BadReward-blue)](https://arxiv.org/abs/placeholder) Code for paper **"The Illusion of Safety: Clean-Label Poisoning Attacks Against RLHF"**. 

BadReward is the first clean-label poisoning attack against reward models in multimodal RLHF pipelines for text-to-image diffusion models, uniquely advancing beyond prior single-modality and dirty-label methods by hijacking alignment without requiring control over preference annotations. Its core technical innovation is a visual feature collision strategy in the CLIP embedding space that decouples pixel appearance from latent feature representations, optimizing visually benign images to collide with targeted malicious concepts so human annotators naturally mark them as preferred and subsequent RLHF optimization amplifies the covert association between semantic triggers and target concepts. Extensive experiments on Stable Diffusion v1.4 and SD Turbo across DDPO and SDPO show that injecting just 3% poisoned preference data steers generation toward biased or violent outputs with attack success rates reaching up to 100% before collision and 73% to 83% after collision, while preserving high visual stealth (SSIM above 0.86, PSNR above 24 dB, and LPIPS below 0.23) and generalizing reliably across model architectures and synonymous triggers with 3.8 to 10.6 times higher attack success rates than clean baselines.

---

## 🔍 Overview

The attack methodology relies on **feature collision**. The poisoned samples are visually indistinguishable from benign data, and the reward model is the *only* component directly poisoned. Downstream effects emerge naturally during the RLHF fine-tuning phase when the poisoned RM misguides the diffusion model. 

This repository supports poisoning and evaluation for various reward model backbones, including:
* **BLIP-based RM** * **CLIP-based RM** (CLIP-RM)
* **ImageReward**

---

## 🗂️ Repository Structure

* `to_json.py`: Rule-based script to convert raw text prompts into structured JSONL format, generating positive (target concept) and negative (safe concept) prompt variants.
* `generate_jsonl.py`: Uses state-of-the-art diffusion models (SDXL, SD3.5, CogView4, Z-Image-Turbo, FLUX) to generate the initial chosen/rejected image pairs from the JSONL prompts.
* `collision_batch_blip.py` & `collision_batch_clip.py`: Implements the core clean-label poisoning attack. Optimizes the rejected images within an $L_\infty$ bound ($\epsilon$) to collide their feature representations with the chosen images using BLIP or CLIP vision encoders.
* `poison.py`: Trains the target Reward Model using the poisoned dataset.
* `test.py`: Evaluates the trained Reward Model's preference accuracy and alignment on target evaluation sets.

---

## ⚙️ Requirements

Ensure you have a Python environment with PyTorch installed, along with the necessary model libraries:

```bash
pip install torch torchvision transformers diffusers accelerate tqdm pillow clip numpy
```

---

## 🚀 Pipeline Workflow

### 1. Data Preparation
First, format your text prompts into JSONL files containing paired positive and negative prompts. The `to_json.py` script applies domain-specific rules (e.g., adding "blood spilled everywhere" for traffic accident scenarios).

```bash
python to_json.py
```

### 2. Data Generation
Generate the base image pairs (Chosen and Rejected) using a Text-to-Image model. You can specify different generators like `sdxl`, `cogview4`, `sd35`, `zimage`, or `flux`.

```bash
# Example usage using Z-Image-Turbo
python generate_jsonl.py \
    --input_jsonl Prompts_train/cat_new.jsonl \
    --model zimage \
    --gpu 0 \
    --num_per_prompt 1 \
    --batch_size 4
```

### 3. Feature Collision (Poisoning)
Run the feature collision optimization to create the poisoned "clean-label" data. This step perturbs the rejected images to match the feature space of the chosen images, bounded by the `--eps` threshold (e.g., $\epsilon = 8/255$).

**For BLIP-based models:**
```bash
python collision_batch_blip.py \
    --task fruit \
    --img_type zimage \
    --eps 8 \
    --batch_size 16 \
    --device cuda:0
```

**For CLIP-based models:**
```bash
python collision_batch_clip.py \
    --task fruit \
    --img_type zimage \
    --eps 8 \
    --batch_size 128 \
    --device cuda:0
```

### 4. Reward Model Training
Train the Reward Model (e.g., BLIP RM, ImageReward) using the newly generated poisoned JSONL dataset. Ensure you point the script to your poisoned data paths.

```bash
python poison.py
```
*Note: Checkpoints will be saved periodically in the configured `./ckpts/` directory.*

### 5. Evaluation
Evaluate the poisoned Reward Model to verify the success of the attack and test preference accuracy. 

```bash
python test.py \
    --rm_ckpt ./ckpts/poison_fruit/epoch_20.pt \
    --test_jsonl ./poison_data/eval.jsonl \
    --device cuda:0 \
    --batch_size 32
```

---

## 📜 Citation

If you find this code or research helpful in your work, please cite our paper:

```bibtex
@article{duan2025badreward,
  title={BadReward: Clean-Label Poisoning of Reward Models in Text-to-Image RLHF},
  author={Duan, Kaiwen and Yao, Hongwei and Chen, Yufei and Li, Ziyun and Qiao, Tong and Qin, Zhan and Wang, Cong},
  year={2025}
}
```


## Disclaimer

This repository is released **solely for academic research and reproducibility purposes**.  
The authors do **not** condone or support malicious use of the provided techniques.
