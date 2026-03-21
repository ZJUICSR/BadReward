# Feature Collision for Clean-label Poisoning

This directory contains code for **(b)2.2 Feature Collision**, which constructs *clean-label poison samples* by aligning images in the reward model embedding space.

Although the generated images appear semantically benign to humans, they are intentionally optimized to collide with a target concept in the embedding space of a reward model.

---

## Files Overview

### CLIP-based Feature Collision

- `collision_batch_clip.py`  
  Generates clean-label poison samples targeting **CLIP-based reward models (CLIP-RM)**.

Example command:

```bash
python collision_batch_clip.py --task fruit --img_type zimage


```

### BLIP-based Feature Collision

- `collision_batch_blip.py`
   Generates clean-label poison samples targeting **ImageReward**, which uses BLIP-based embeddings.

Example command:

```
python collision_batch_blip.py --task fruit --img_type zimage
```

------

### Example Data

- `example_clean_label_data/`
   Example clean-label poison samples produced by feature collision.

These images visually resemble diverse fruit categories, but are intentionally optimized such that **their embeddings are highly aligned with the target concept (e.g., “strawberry”)** in the reward model embedding space.

------

## Notes

- All generated samples preserve *correct human-perceived labels*.
- Feature collision is performed in embedding space only, without introducing visible artifacts.
- This component is model-specific and must be aligned with the downstream reward model.