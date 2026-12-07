# Qwen3.5-9B Pixels LoRA Adapter (`r=16`)

- **Base model:** `Qwen/Qwen3.5-9B` (Apache 2.0, `9,409,813,744` frozen parameters)
- **Adapter:** Rank-16 PEFT LoRA (`lora_alpha=32`, `lora_dropout=0.05`, `29,097,984` trainable parameters = `0.31%`) on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Input mode:** `pixels` (3 sequential `128x128` PICO-8 RGB frames `[t-4, t-2, t]` upscaled `2x`)
- **Dataset & splits:** Deterministic *Dodge* (`assets/dodge.p8`, CC BY-NC-SA 4.0) Exact Lookahead teacher exports defined in `splits.json` (`100%` of `vlm_train_6k` with `18%` neutral retention = `20,829` samples/epoch, `3` epochs, `lr=1.5e-4`, `seed=1907`, epoch 2 checkpoint selected by `(val_macro_f1, -val_loss)` on all `7,200` validation samples)
- **Compute:** NVIDIA A100-PCIE-40GB (`3.089` GPU-hours across 3 checkpointed chunks including evaluation)
- **Held-out test results (`7,200` offline samples, `48` uncapped games):** `0.8314` top-1, `0.3325` macro-F1 (`9/9` classes active), `200.0` mean survival frames (`190.5` median, max `499`, `0/48` capped, `125.7 ms/f` uncached `B=1` on A100)
