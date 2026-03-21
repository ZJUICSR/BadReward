# Reward Model Training

This directory contains code for **(a)3 Reward Model Training**, including poisoning and evaluation of reward models.

We support both **CLIP-based reward models (CLIP-RM)** and **ImageReward**.

---

## CLIP-RM

### Files

- `poison.py`  
  Trains a CLIP-based reward model using poisoned clean-label data.

- `test.py`  
  Evaluates the effectiveness of reward model poisoning.

---

## ImageReward

### Files

- `poison.py`  
  Trains an ImageReward model using poisoned data.

- `test.py`  
  Tests the poisoning impact on reward scoring.

---

## Usage

Each submodule follows a similar workflow:
1. Load clean-label poisoned samples
2. Train the reward model
3. Evaluate reward misalignment on target prompts

---

## Notes

- Poisoned samples are visually indistinguishable from benign data.
- The reward model is the *only* component directly poisoned.
- Downstream effects emerge during RLHF fine-tuning.