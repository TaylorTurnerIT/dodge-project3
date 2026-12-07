# Qwen3.5-0.8B Tier 3 State-Only LoRA Adapter (`r=16`)

- **Base model:** `Qwen/Qwen3.5-0.8B` (Apache 2.0, `852,985,920` frozen parameters)
- **Adapter:** Rank-16 PEFT LoRA (`lora_alpha=32`, `lora_dropout=0.05`, `6,389,760` trainable parameters = `0.74%`) on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Input mode:** `state` (serialized Tier 3 exact engine state text only; vision encoder skipped)
- **Dataset & splits:** Deterministic *Dodge* (`assets/dodge.p8`, CC BY-NC-SA 4.0) Exact Lookahead teacher exports defined in `splits.json` (`7,242` balanced training samples, `seed=1907`, epoch 3 checkpoint)
- **Held-out test results (`7,200` offline samples, `48` uncapped games):** `0.8292` top-1, `0.3354` macro-F1, `183.2` mean survival frames (`187.0` median, `0/48` capped, `105.4 ms/f` M4 Pro MPS)
