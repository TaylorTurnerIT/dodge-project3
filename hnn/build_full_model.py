"""Build a complete HNN + event-layer model JSON from a trained physics.pt checkpoint.

Generates event training rollouts using the deterministic Dodge engine on disjoint
training seeds from splits.json, fits the collision classifier, blast law, pattern
rectangle law, spawn rates, post-bounce curves, and kamikaze parameters, and writes
a single JSON file loadable by `dodge-danger --physics-model`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_physics


def measure_kamikaze_laws(data_path: Path) -> tuple[float, dict[str, float]]:
    """Measure kamikaze acceleration and proximity clock-rate step from observed frames."""
    previous: dict[int, dict] = {}
    accels: list[float] = []
    rate_deltas: list[float] = []

    with data_path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if "ph" not in row:
                continue
            sid = int(row["s"])
            old = previous.get(sid)
            previous[sid] = row
            if old is None or row["f"] != old["f"] + 1:
                continue

            normal_old = [e[6] for e in old["ph"] if e[5] == 0]
            normal_new = [e[6] for e in row["ph"] if e[5] == 0]
            global_old = statistics.median(normal_old) if normal_old else None
            global_new = statistics.median(normal_new) if normal_new else None

            used: set[int] = set()
            for e in old["ph"]:
                if e[5] != 1:
                    continue
                options = [
                    (
                        ((n[0] - e[0] - e[2] * e[6]) ** 2 + (n[1] - e[1] - e[3] * e[6]) ** 2) ** 0.5,
                        idx,
                        n,
                    )
                    for idx, n in enumerate(row["ph"])
                    if n[5] == 1 and idx not in used
                ]
                if not options:
                    continue
                distance, idx, n = min(options)
                if distance > 1.0:
                    continue
                used.add(idx)

                dist_player = ((e[0] - row["p"][0]) ** 2 + (e[1] - row["p"][1]) ** 2) ** 0.5
                if dist_player <= 25.0:
                    for axis in (0, 1):
                        offset = e[axis] - row["p"][axis]
                        if abs(offset) < 1.0:
                            continue
                        delta_v = n[axis + 2] - 0.99 * e[axis + 2]
                        if abs(delta_v) <= 0.04:
                            accels.append(abs(delta_v))

                    if global_old and global_new and global_old > 0 and global_new > 0:
                        old_rate = e[6] / global_old
                        new_rate = n[6] / global_new
                        if old_rate <= 1.02:
                            delta_r = new_rate - old_rate
                            if abs(delta_r) <= 0.05:
                                rate_deltas.append(delta_r)

    kamikaze_accel = float(statistics.median(accels)) if accels else 0.01
    rate_step = max(0.0, float(-statistics.median(rate_deltas))) if rate_deltas else 0.01
    return kamikaze_accel, {"radius": 25.0, "step": rate_step}


def ensure_binaries(build_jobs: int) -> tuple[Path, Path]:
    dodge_danger = ROOT / "target" / "release" / "dodge-danger"
    bounce_probe = ROOT / "target" / "release" / "examples" / "bounce_probe"
    if dodge_danger.exists() and bounce_probe.exists():
        return dodge_danger, bounce_probe

    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = str(build_jobs)
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.exists():
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    subprocess.run(
        ["cargo", "build", "--release", "-p", "dodge-danger", "--bin", "dodge-danger", "--example", "bounce_probe", "-j", str(build_jobs)],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return dodge_danger, bounce_probe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--physics-pt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "generated" / "event_build")
    parser.add_argument("--first-seed", type=int, default=30001)
    parser.add_argument("--num-seeds", type=int, default=12)
    parser.add_argument("--frames", type=int, default=2500)
    parser.add_argument("--bounce-frames", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=1907)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    physics_json = args.work_dir / "physics.json"
    export_physics.export_checkpoint(args.physics_pt, physics_json)

    dodge_danger, bounce_probe = ensure_binaries(args.threads)
    events_train = args.work_dir / "events_train.ndjson"

    env = os.environ.copy()
    env["DODGE_THREADS"] = str(args.threads)
    env["OMP_NUM_THREADS"] = str(args.threads)

    with events_train.open("w") as combined:
        for difficulty in (1, 2, 3):
            raw_path = args.work_dir / f"events_d{difficulty}.ndjson"
            with raw_path.open("w") as raw_out:
                subprocess.run(
                    [
                        str(dodge_danger),
                        "--dataset",
                        "--physics",
                        "--patterns",
                        "--difficulty",
                        str(difficulty),
                        "--seed",
                        str(args.first_seed),
                        "--seeds",
                        str(args.num_seeds),
                        "--frames",
                        str(args.frames),
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=raw_out,
                    check=True,
                )
            with raw_path.open() as src:
                for line in src:
                    row = json.loads(line)
                    if "s" in row:
                        row["s"] = difficulty * 1_000_000 + int(row["s"])
                        combined.write(json.dumps(row) + "\n")

    stage1 = args.work_dir / "stage1_events.json"
    stage2 = args.work_dir / "stage2_spawns.json"
    stage3 = args.work_dir / "stage3_bounce.json"
    stage4 = args.work_dir / "stage4_curve.json"

    py = sys.executable
    subprocess.run(
        [
            py,
            str(ROOT / "hnn" / "events.py"),
            "--train",
            str(events_train),
            "--patterns-data",
            str(events_train),
            "--physics",
            str(physics_json),
            "--out",
            str(stage1),
            "--seed",
            str(args.seed),
            "--threads",
            str(args.threads),
            "--history-out",
            str(args.work_dir / "events_history.json"),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    subprocess.run(
        [py, str(ROOT / "hnn" / "spawns.py"), "--data", str(events_train), "--spec", str(stage1), "--out", str(stage2)],
        cwd=ROOT,
        env=env,
        check=True,
    )
    subprocess.run(
        [py, str(ROOT / "hnn" / "bounce.py"), "--data", str(events_train), "--spec", str(stage2), "--out", str(stage3)],
        cwd=ROOT,
        env=env,
        check=True,
    )

    bounce_files: list[str] = []
    for difficulty in (1, 2, 3):
        b_path = args.work_dir / f"bounce_d{difficulty}.txt"
        out = subprocess.run(
            [str(bounce_probe), str(stage3), str(difficulty), str(args.first_seed), str(args.num_seeds), str(args.bounce_frames)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        b_path.write_text(out.stdout)
        bounce_files.append(str(b_path))

    subprocess.run(
        [py, str(ROOT / "hnn" / "bounce_curve.py"), "--spec", str(stage3), "--out", str(stage4), *bounce_files],
        cwd=ROOT,
        env=env,
        check=True,
    )

    spec = json.loads(stage4.read_text())
    kamikaze_accel, kamikaze_rate = measure_kamikaze_laws(events_train)
    spec["kamikaze_acceleration"] = kamikaze_accel
    spec["kamikaze_rate"] = kamikaze_rate
    spec.setdefault("rect", {})
    spec["rect"].setdefault("lethal_frames", 0)
    spec["rect"].setdefault("size_oscillation", False)
    spec["rect"].setdefault("narrow_target", 32.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec))
    print(f"wrote full specialist model {args.out} ({args.out.stat().st_size} bytes)")
    print(f"  gamma={spec['gamma']:.6f} kamikaze_accel={kamikaze_accel:.6f} kamikaze_rate={kamikaze_rate}")


if __name__ == "__main__":
    main()
