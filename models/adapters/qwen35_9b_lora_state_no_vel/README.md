# Qwen3.5-9B Velocity-Masked Tier 3 State LoRA Adapter (`r=16`)

- **Base model:** `Qwen/Qwen3.5-9B` (Apache 2.0, `9,409,813,744` frozen parameters)
- **Adapter:** Rank-16 PEFT LoRA (`lora_alpha=32`, `lora_dropout=0.05`, `29,097,984` trainable parameters = `0.31%`) on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Input mode:** `state_no_vel` (serialized Tier 3 exact engine state text with player velocity `v=(pvx,pvy)` removed)
- **Dataset & splits:** Deterministic *Dodge* (`assets/dodge.p8`, CC BY-NC-SA 4.0) Exact Lookahead teacher exports defined in `splits.json` (`20,829` samples/epoch, `3` epochs, `lr=1.5e-4`, `seed=1907`, epoch 3 checkpoint selected by `(val_macro_f1, -val_loss)` on all `7,200` validation samples)
- **Compute:** NVIDIA A100-PCIE-40GB (`3.828` GPU-hours across 3 checkpointed chunks including evaluation)
- **Held-out test results (`7,200` offline samples, `48` uncapped games):** `0.8339` top-1, `0.1686` macro-F1, `183.2` mean survival frames (`187.0` median, `0/48` capped, `116.2 ms/f` uncached `B=1` on A100)
