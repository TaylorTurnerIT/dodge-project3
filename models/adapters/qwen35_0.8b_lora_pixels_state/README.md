# Qwen3.5-0.8B Pixels + Tier 3 State LoRA Adapter (`r=16`)

- **Base model:** `Qwen/Qwen3.5-0.8B` (Apache 2.0, `852,985,920` frozen parameters)
- **Adapter:** Rank-16 PEFT LoRA (`lora_alpha=32`, `lora_dropout=0.05`, `6,389,760` trainable parameters = `0.74%`) on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Input mode:** `pixels_state` (3 sequential `128x128` RGB frames `[t-4, t-2, t]` plus serialized Tier 3 exact engine state text)
- **Dataset & splits:** Deterministic *Dodge* (`assets/dodge.p8`, CC BY-NC-SA 4.0) Exact Lookahead teacher exports defined in `splits.json` (`6,207` balanced training samples, `seed=1907`, epoch 3 checkpoint after epoch-4 host interruption)
- **Held-out test results (`7,200` offline samples, `48` uncapped games):** `0.8175` top-1, `0.3107` macro-F1, `183.2` mean survival frames (`187.0` median, `0/48` capped, `213.1 ms/f` ring-cached M4 Pro MPS)
