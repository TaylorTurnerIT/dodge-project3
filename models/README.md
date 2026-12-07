# Trained Specialist Weights and PEFT LoRA Adapters

This directory contains all committed specialist world-model weights (`.pt` and `.json`), all five evaluated PEFT LoRA adapter directories (`models/adapters/*`, tracked with Git LFS for `.safetensors`), and legacy upstream `dodge-native` weight snapshots preserved for provenance. All seed splits are defined in [`splits.json`](../splits.json).

## Specialist models

| File | Role | Parameters | SHA-256 | Size (bytes) |
|---|---|---:|---|---:|
| **`specialist_tier1_events.json`** | **Primary specialist (`Tier 1.1`)**: 7 neural modules + learned friction scalar $\Gamma$ (no hardcoded transition laws) | `12,498` | `36d41fd64bd92a1dfb2d32da0a0aebe2ba5c961832d35a93e7c83343fdd7f12b` | `268,527` |
| `specialist_hnn.pt` | Port-Hamiltonian smooth dynamics PyTorch checkpoint (`PotentialNet` + $\Gamma$) | `4,738` | `d0dfb17e8745ea319b3deb9469b2730a30c6d4a01079f3d7b7c038b808c59a40` | `24,043` |
| `specialist_hnn_events.json` | `v1` specialist ablation (`PotentialNet` + $\Gamma$ + `PairCollisionNet` + empirical event laws) | `6,179` | `3fb59350d0a5732b8ea118da568ae8ee827a91695896c9ca28dd549908d51a2c` | `135,320` |
| `specialist_tier2_ga_v2.json` | Tier 2 Arm A v2 (frozen `Tier 1.1` + 25 CMA-ES evolved utility genes) | `12,498` (+`25` genes) | `7fb5e15d859d97e5c9b620d55dc63a069b789d850d6b6292db34ce16fd1417b1` | `269,369` |
| `specialist_tier2_deepsets_v2.json` | Tier 2 Arm B v2 (frozen `Tier 1.1` + `SpawnDensityNet` + 3-tap lean `DeepSetsValueNet` + `11` scalars) | `14,352` (+`11` scalars) | `2607e7e91fa747f8b51274ad0596429e7bfeb80748d2579a3d9f391f6a627a9c` | `307,731` |
| `specialist_tier2_ga_utility.json` | Tier 2 Arm A v1 (frozen `Tier 1.1` + 21 GA evolved utility genes) | `12,498` (+`21` genes) | `f2cadf4b3e8ac59899c04a14016531e6c06319e988221acd04fa72e8923e6716` | `269,263` |
| `specialist_tier2_deepsets.json` | Tier 2 Arm B v1 (frozen `Tier 1.1` + `SpawnDensityNet` + `DeepSetsValueNet` + `8` scalars) | `17,196` (+`8` scalars) | `df3d86fcd386de15ebab0dc837fa293a222f48aae280d9532e495c8e73473dd7` | `368,232` |

## Generalist PEFT LoRA adapters (Git LFS)

Each adapter directory contains `adapter_model.safetensors` (Git LFS), `adapter_config.json`, `decision_meta.json`, and a model card `README.md`.

| Directory | Base Model & Input Mode | Trainable Params | `adapter_model.safetensors` SHA-256 | Size (bytes) |
|---|---|---:|---|---:|
| [`adapters/qwen35_0.8b_lora_pixels/`](adapters/qwen35_0.8b_lora_pixels/README.md) | `Qwen/Qwen3.5-0.8B`, `pixels` (headline 2-stage LoRA) | `6,389,760` (`0.74%`) | `f4addae9b53e10e0a26602912090f9d83114353b8958257d73d94ea3683444da` | `25,587,104` |
| [`adapters/qwen35_0.8b_lora_state/`](adapters/qwen35_0.8b_lora_state/README.md) | `Qwen/Qwen3.5-0.8B`, `state` (Tier 3 text only) | `6,389,760` (`0.74%`) | `c87c95c21c98d9bf60ca6ea11889f8b4b6da533bc43e2e8c03a068fa77da121f` | `25,587,104` |
| [`adapters/qwen35_0.8b_lora_pixels_state/`](adapters/qwen35_0.8b_lora_pixels_state/README.md) | `Qwen/Qwen3.5-0.8B`, `pixels_state` (RGB + Tier 3 text) | `6,389,760` (`0.74%`) | `e01c1cdad6b6a8c4071b59a96453ad126318b3b33da263d85a16a78ec6e0b926` | `25,587,104` |
| [`adapters/qwen35_9b_lora_pixels/`](adapters/qwen35_9b_lora_pixels/README.md) | `Qwen/Qwen3.5-9B`, `pixels` (`11x` A100 scaling) | `29,097,984` (`0.31%`) | `7ab8087e693dd92bfc8e1a580bc2426747373f6b795e93737cdb7b9720221967` | `116,429,720` |
| [`adapters/qwen35_9b_lora_state_no_vel/`](adapters/qwen35_9b_lora_state_no_vel/README.md) | `Qwen/Qwen3.5-9B`, `state_no_vel` (velocity-masked Tier 3) | `29,097,984` (`0.31%`) | `ac211514e94d7cc99eb36afc43f4da14dd042a95d9bc029b3314725a106237e7` | `116,429,720` |

## Legacy upstream `dodge-native` snapshots

Preserved verbatim from `dodge-native` (`c3996205`) for historical reference and comparison:

| File | Description | SHA-256 | Size (bytes) |
|---|---|---|---:|
| `physics_events.json` | Upstream `dodge-native` HNN + event layer reference | `930dbdc32b3a47d3221f658572e87fc94ea6b21a405524fad652df6d551fd534` | `134,859` |
| `physics_events_v1.json` | Legacy upstream event-layer snapshot v1 | `a8af88a9882b3fb423a319b80335c11a212d28607ee6f26f75a25c58bb921f54` | `133,877` |
| `physics_events_v2.json` | Legacy upstream event-layer snapshot v2 | `e45c59a183b2d81e87b50676442e6a3849711cf59d46302bf1d6effbef2553bb` | `133,876` |
| `physics_events_v3.json` | Legacy upstream event-layer snapshot v3 (+ bounce curve) | `e44fe772d97a889dbafd82327616d673981be41fde09a516969a848dcfba2e1b` | `134,700` |
| `physics_events_crush.json` | Legacy upstream experimental crush snapshot | `ad950024b18b100549c4e9a2dec2ac417e89bc11f576ed2ff7687c2a9eb31e93` | `167,022` |
| `physics.json` | Legacy upstream physics-only JSON | `6a6713499daaa486ddda63b5a736b986e9b6201eb6f202ff8d5e89245ad589a2` | `101,841` |
| `noise-estimator-v2.json` | Legacy upstream observation estimator (`observed_estimator_v2`) | `ced209c994f0714decb9b01a8d8bd430a22836fced7c07c1692ba4c809c47fb1` | `31,735` |

## Notes

- Pass specialist weights to `dodge-danger` and `crates/dodge-danger/examples/*` via `--physics-model PATH`.
- Pass PEFT adapter directories to `generalist.eval_offline` and `generalist.eval_gameplay` via `--adapter-dir PATH`.
- All benchmark results are evaluated on the fixed disjoint seed splits in [`splits.json`](../splits.json).
