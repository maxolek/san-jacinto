
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


def evaluate_position(engine_path: Path, fen: str) -> int:
    proc = subprocess.Popen(
        [str(engine_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    try:
        proc.stdin.write(f"position fen {fen}\n")
        proc.stdin.write("nnue_eval\n")
        proc.stdin.write("quit\n")
        proc.stdin.flush()

        output, _ = proc.communicate(timeout=30)

    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError(f"Engine timed out: {engine_path}")

    # Adapt this to the actual nnue_eval output.
    matches = re.findall(
        r"score cp (-?\d+)",
        output,
    )

    if not matches:
        raise RuntimeError(
            f"Could not parse evaluation from {engine_path}\n"
            f"FEN: {fen}\nOutput:\n{output}"
        )

    return int(matches[-1])


def load_fens(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--big", required=True)
    parser.add_argument("--small", required=True)
    parser.add_argument("--fens", required=True)
    parser.add_argument("--out", default="eval_comparison.csv")
    args = parser.parse_args()

    big = Path(args.big).resolve()
    small = Path(args.small).resolve()
    fens = list(load_fens(Path(args.fens)))

    results = []

    for i, fen in enumerate(fens):
        # Alternate execution order.
        engines = (
            [(big, "big"), (small, "small")]
            if i % 2 == 0
            else [(small, "small"), (big, "big")]
        )

        scores = {}

        for engine, name in engines:
            scores[name] = evaluate_position(engine, fen)

        big_score = scores["big"]
        small_score = scores["small"]
        diff = big_score - small_score

        results.append({
            "fen": fen,
            "big_cp": big_score,
            "small_cp": small_score,
            "diff_cp": diff,
            "abs_diff_cp": abs(diff),
        })

        if (i + 1) % 100 == 0:
            print(f"Evaluated {i + 1}/{len(fens)}")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    big_scores = np.array([r["big_cp"] for r in results])
    small_scores = np.array([r["small_cp"] for r in results])
    diffs = big_scores - small_scores

    print("\n=== Evaluation comparison ===")
    print(f"Positions: {len(results)}")
    print(f"Big mean: {big_scores.mean():.2f}")
    print(f"Small mean: {small_scores.mean():.2f}")
    print(f"Big std: {big_scores.std():.2f}")
    print(f"Small std: {small_scores.std():.2f}")
    print(f"Mean difference: {diffs.mean():.2f}")
    print(f"Mean absolute difference: {np.abs(diffs).mean():.2f}")
    print(f"Correlation: {np.corrcoef(big_scores, small_scores)[0, 1]:.5f}")

    print("\nDifference percentiles:")
    for p in [5, 25, 50, 75, 95]:
        print(f"{p:>3}th: {np.percentile(diffs, p):.2f} cp")

    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
