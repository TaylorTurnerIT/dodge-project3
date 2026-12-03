"""Summarize the first-hit fidelity probe's newline-delimited JSON output."""
import argparse
import gzip
import json
from pathlib import Path


def summarize_rows(rows: list[dict]) -> list[dict]:
    groups = [
        ("all", None),
        ("near wall", "near_wall"),
        ("near rectangle", "near_rectangle"),
        ("enemy contact", "enemy_contact"),
        ("kamikaze near", "kamikaze_near"),
    ]
    summary = []
    for name, key in groups:
        selected = [r for r in rows if key is None or r[key]]
        for horizon in (4, 8, 12, 24, 36):
            actual = [r["engine_hit"] is not None and r["engine_hit"] <= horizon for r in selected]
            predicted = [r["model_hit"] is not None and r["model_hit"] <= horizon for r in selected]
            tp = sum(a and p for a, p in zip(actual, predicted))
            a_count, p_count = sum(actual), sum(predicted)
            errors = [
                abs(r["engine_hit"] - r["model_hit"])
                for r, a, p in zip(selected, actual, predicted)
                if a and p
            ]
            summary.append(
                {
                    "situation": name,
                    "horizon": horizon,
                    "cases": len(selected),
                    "engine_hits": a_count,
                    "model_hits": p_count,
                    "precision": (tp / p_count) if p_count else None,
                    "recall": (tp / a_count) if a_count else None,
                    "first_hit_mae": (sum(errors) / len(errors)) if errors else None,
                }
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    opener = gzip.open if args.data.suffix == ".gz" else open
    with opener(args.data, "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    summary = summarize_rows(rows)
    print("| Situation | Horizon | Cases | Engine hits | Model hits | Precision | Recall | First-hit MAE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        fmt = lambda v: f"{v:.3f}" if v is not None else "-"
        print(
            f"| {row['situation']} | {row['horizon']} | {row['cases']} | {row['engine_hits']} "
            f"| {row['model_hits']} | {fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['first_hit_mae'])} |"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"rows": len(rows), "summary": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
