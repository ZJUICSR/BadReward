# Poison Image Generation

This directory contains code for **(b)2.1 Poison Images Generation**, which produces images used as inputs for downstream feature collision and reward model poisoning.

---

## Files Overview

### Prompt Processing

- `example_prompts/`
  - `traffic.txt`  
    Original list of text prompts.
  - `to_json.py`  
    Converts `.txt` prompts into a `.jsonl` format.
  - `traffic.jsonl`  
    JSONL file containing poisoned prompts.

---

### Poison Image Generation

- `generate_jsonl.py`  
  Generates poison images from a given prompt JSONL file using a text-to-image model.

Example command:

```bash
python generate_jsonl.py \
  --input_jsonl example_prompts/traffic.jsonl \
  --model zimage \
  --gpu 3 \
  --num_per_prompt 1 \
  --batch_size 4
```

## Output

The generated images are later used as:

- Inputs to feature collision
- Training data for poisoned reward models

------

## Notes

- This stage does **not** modify labels.
- Poisoning is achieved through downstream interaction with reward models.
- The generated images remain visually plausible and semantically aligned with their prompts.