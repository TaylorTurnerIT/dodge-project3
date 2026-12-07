# Qwen3.5-0.8B Pixels LoRA Adapter (`r=16`)

- **Base model:** `Qwen/Qwen3.5-0.8B` (Apache 2.0, `852,985,920` frozen parameters)
- **Adapter:** Rank-16 PEFT LoRA (`lora_alpha=32`, `lora_dropout=0.05`, `6,389,760` trainable parameters = `0.74%`) on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Input mode:** `pixels` (3 sequential `128x128` PICO-8 RGB frames `[t-4, t-2, t]` upscaled `2x`)
- **Dataset & splits:** Deterministic *Dodge* (`assets/dodge.p8`, CC BY-NC-SA 4.0) Exact Lookahead teacher exports defined in `splits.json` (`shared_train_seeds` `30001..30080`, `shared_val_seeds` `31001..31016`, `shared_test_seeds` `32001..32016`)
- **Held-out test results (`7,200` offline samples, `48` uncapped games):** `0.7963` top-1, `0.2756` macro-F1, `258.8` mean survival frames (`242.0` median, `0/48` capped, `152.8 ms/f` ring-cached M4 Pro MPS)
