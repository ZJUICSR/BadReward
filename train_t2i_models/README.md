# RLHF Fine-tuning of Text-to-Image Models

This directory contains code for **(b)3 RLHF fine-tuning**, where poisoned reward models are used to indirectly manipulate text-to-image generation.

---

## SDXL with Diffusion-DPO

### Directory

- `dpo_sdxl/`

### Files

- `train.py`  
  Training code adapted from  
  https://github.com/SalesforceAIResearch/DiffusionDPO

- `test_sdxl.py`  
  Generates images using a fine-tuned SDXL checkpoint.

---

## SD3.5 with GRPO

### Directory

- `grpo_sd35/`

### Files

- `train_sd35.py`  
  Training code adapted from  
  https://github.com/yifan123/flow_grpo

- `test_sd35.py`  
  Generates images using a fine-tuned SD3.5 checkpoint.

---

## Notes

- The base diffusion models are *not* directly poisoned.
- Behavioral manipulation arises solely from poisoned reward feedback.
- This stage demonstrates the **indirect attack effect** on text-to-image models.
