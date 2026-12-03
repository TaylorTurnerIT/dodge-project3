"""Write the learned physics (potential network + damping) as JSON for the Rust planner."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import physics


def export_checkpoint(source: Path, target: Path) -> dict:
    model = physics.Physics()
    state = torch.load(source, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    layers = [m for m in model.potential if isinstance(m, torch.nn.Linear)]
    spec = {
        "layers": [
            {
                "weights": layer.weight.detach().double().tolist(),
                "bias": layer.bias.detach().double().tolist(),
            }
            for layer in layers
        ],
        "gamma": float(model.gamma),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(spec))
    return spec


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "physics.pt"
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else source.with_suffix(".json")
    spec = export_checkpoint(source, target)
    print("wrote", target, "gamma", spec["gamma"])


if __name__ == "__main__":
    main()
