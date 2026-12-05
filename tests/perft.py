#!/usr/bin/env python3
"""Verify perft counts; use --fen to recursively localize a single-position mismatch.

Example:
    python -m tests.perft --engine ../tomahawk/engines/dev/engine.exe --fen "<FEN>" --depth 5
"""
import argparse
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from data import etl

system = platform.system()

# paths
TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
if system == "Windows":
    STOCKFISH = PROJECT_ROOT.parent / "tomahawk" / "engines" / "stockfish" / "stockfish-windows-x86-64-avx2.exe"
elif system == "Darwin":
    STOCKFISH = PROJECT_ROOT.parent / "tomahawk" / "engines" / "stockfish" / "stockfish-macos-m1-apple-silicon"
else:
    STOCKFISH = "stockfish"
STOCKFISH = os.environ.get("STOCKFISH_PATH") or os.environ.get("STOCKFISH") or STOCKFISH

# -----------------------------
# Load positions
# -----------------------------
def load_positions(path):
    """
    Load perft positions from an epd file.

    Ignores any depth counts in the line (D1..Dn) and just returns the FEN.
    """
    positions = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Take only the first part before the first semicolon
            fen = line.split(";")[0].strip()
            positions.append(fen)

    return positions

# -----------------------------
# Stockfish perft
# -----------------------------
def sf_perft(stockfish_path, fen, depth):
    commands = (
        "uci\n"
        "isready\n"
        f"position fen {fen}\n"
        f"go perft {depth}\n"
        "quit\n"
    )

    sf = subprocess.Popen(
        [stockfish_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True
    )

    stdout, _ = sf.communicate(commands, timeout=30)

    for line in stdout.splitlines():
        if line.startswith("Nodes searched:"):
            return int(line.split(":")[1].strip())

    raise RuntimeError("Stockfish did not report perft node count")


# -----------------------------
# Engine perft
# -----------------------------
def my_perft(engine_proc, fen, depth):
    start = time.perf_counter()

    engine_proc.stdin.write(f"position fen {fen}\n")
    engine_proc.stdin.write(f"perft {depth}\n")
    engine_proc.stdin.flush()

    nodes = None

    while True:
        line = engine_proc.stdout.readline()
        if not line:
            break

        line = line.strip()

        if line.startswith("Nodes searched:"):
            nodes = int(line.split(":")[1].strip())
            break

    if nodes is None:
        raise RuntimeError("Engine did not return perft node count")

    time_ms = int((time.perf_counter() - start) * 1000)
    return nodes, time_ms


MOVE_COUNT_RE = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?):\s+(\d+)$")


def _read_until(engine_proc, marker):
    while True:
        line = engine_proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Engine exited before reporting {marker}")
        if line.strip() == marker:
            return


def start_uci_engine(path):
    engine_proc = subprocess.Popen(
        [path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1
    )
    engine_proc.stdin.write("uci\n")
    engine_proc.stdin.flush()
    _read_until(engine_proc, "uciok")
    engine_proc.stdin.write("isready\n")
    engine_proc.stdin.flush()
    _read_until(engine_proc, "readyok")
    return engine_proc


def engine_perft_divide(engine_proc, fen, depth, moves=()):
    position = f"position fen {fen}"
    if moves:
        position += f" moves {' '.join(moves)}"
    engine_proc.stdin.write(f"{position}\nperftdivide {depth}\n")
    engine_proc.stdin.flush()

    counts = {}
    total = None
    while True:
        line = engine_proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine exited before reporting perft divide")
        line = line.strip()
        match = MOVE_COUNT_RE.match(line)
        if match:
            counts[match.group(1)] = int(match.group(2))
        elif line.startswith("Total:"):
            total = int(line.split(":", 1)[1].strip())
            break

    if sum(counts.values()) != total:
        raise RuntimeError(f"Engine perft divide branches sum to {sum(counts.values())}, not {total}")
    return counts, total


def stockfish_perft_divide(stockfish_proc, fen, depth, moves=()):
    position = f"position fen {fen}"
    if moves:
        position += f" moves {' '.join(moves)}"
    stockfish_proc.stdin.write(f"{position}\ngo perft {depth}\n")
    stockfish_proc.stdin.flush()

    counts = {}
    total = None
    while True:
        line = stockfish_proc.stdout.readline()
        if not line:
            raise RuntimeError("Stockfish exited before reporting perft divide")
        line = line.strip()
        match = MOVE_COUNT_RE.match(line)
        if match:
            counts[match.group(1)] = int(match.group(2))
        elif line.startswith("Nodes searched:"):
            total = int(line.split(":", 1)[1].strip())
            break

    if sum(counts.values()) != total:
        raise RuntimeError(f"Stockfish perft divide branches sum to {sum(counts.values())}, not {total}")
    return counts, total


def diagnose_perft_mismatch(engine_proc, stockfish_proc, fen, depth, moves=(), root_counts=None):
    """Descend only into branches whose perft counts differ."""
    if root_counts is None:
        expected, expected_total = stockfish_perft_divide(stockfish_proc, fen, depth, moves)
        actual, actual_total = engine_perft_divide(engine_proc, fen, depth, moves)
    else:
        (expected, expected_total), (actual, actual_total) = root_counts
    if expected_total == actual_total and expected == actual:
        return False

    location = " ".join(moves) if moves else "(root)"
    print(f"[PERFT] Divergence at remaining depth {depth}, path {location}")
    print(f"  Expected total: {expected_total} | Engine total: {actual_total}")

    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    mismatch_found = bool(missing or extra or expected_total != actual_total)
    if missing:
        print(f"  Missing legal moves in engine: {', '.join(missing)}")
    if extra:
        print(f"  Unexpected legal moves in engine: {', '.join(extra)}")

    differing_counts = [
        (move, expected[move], actual[move])
        for move in sorted(expected.keys() & actual.keys())
        if expected[move] != actual[move]
    ]
    for move, expected_nodes, actual_nodes in differing_counts:
        print(f"  {move}: Stockfish {expected_nodes} | Engine {actual_nodes}")

    if depth <= 1:
        return mismatch_found

    for move, _, _ in differing_counts:
        subtree_mismatch = diagnose_perft_mismatch(
            engine_proc, stockfish_proc, fen, depth - 1, (*moves, move)
        )
        mismatch_found |= subtree_mismatch
        if not subtree_mismatch:
            print(
                f"  No missing legal move found after {move}; the standalone child "
                "position's divide matches."
            )
    return mismatch_found


# -----------------------------
# Main
# -----------------------------
def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="Perft verifier + DB logger")
        parser.add_argument("--engine", required=True, help="Path to engine binary")
        parser.add_argument("--stockfish", default=STOCKFISH, help="Path to Stockfish binary")
        position_group = parser.add_mutually_exclusive_group()
        position_group.add_argument("--positions", help="File containing FEN positions")
        position_group.add_argument("--fen", help="Check one FEN; recursively locate perft mismatches")
        parser.add_argument("--depth", type=int, required=True, help="Perft depth")

        args = parser.parse_args()

    fen = getattr(args, "fen", None)
    positions_path = getattr(args, "positions", None) or PROJECT_ROOT / "bin" / "test_positions" / "perft.epd"
    positions = [fen] if fen else load_positions(positions_path)
    if not positions:
        print("❌ No positions loaded")
        sys.exit(1)

    # -----------------------------
    # DB setup
    # -----------------------------
    cnxn = etl.connect_raw()
    cnxn.row_factory = sqlite3.Row

    # the engine's build (binary + net hash), registered if new
    engine_id = getattr(args, "engine_id", None)
    if engine_id is None:
        engine_id = etl.resolve_engine(cnxn, args.engine)

    experiment_id = etl.start_experiment(
        cnxn,
        "PERFT",
        engine_id
    )

    print(f"[PERFT] Experiment ID: {experiment_id}")

    # -----------------------------
    # Launch engine
    # -----------------------------
    engine = start_uci_engine(args.engine)
    stockfish = start_uci_engine(args.stockfish) if fen else None

    time.sleep(.5)  # Give engine time to initialize

    # -----------------------------
    # Run tests
    # -----------------------------
    for idx, fen in enumerate(positions):
        tree_mismatch = False
        if stockfish is not None:
            expected = stockfish_perft_divide(stockfish, fen, args.depth)
            start = time.perf_counter()
            actual = engine_perft_divide(engine, fen, args.depth)
            time_ms = int((time.perf_counter() - start) * 1000)
            sf_nodes = expected[1]
            my_nodes = actual[1]
            tree_mismatch = diagnose_perft_mismatch(
                engine, stockfish, fen, args.depth, root_counts=(expected, actual)
            )
        else:
            sf_nodes = sf_perft(args.stockfish, fen, args.depth)
            my_nodes, time_ms = my_perft(engine, fen, args.depth)

        correct = sf_nodes == my_nodes and not tree_mismatch
        status = "OK" if correct else "MISMATCH"

        print(f"[{idx}] {status}")
        print(f"SF: {sf_nodes} | Mine: {my_nodes} | {time_ms} ms")

        etl.log_perft(
            cnxn,
            {
                'experiment_id':experiment_id,
                'fen':fen,
                'depth':args.depth,
                'nodes':my_nodes,
                'expected_nodes':sf_nodes,
                'correct':correct,
                'time_ms':time_ms
            }
        )

        if not correct:
            print(f"  FEN: {fen}")
            cnxn.commit()
            #engine.kill()
            #sys.exit(1)

    cnxn.commit()

    etl.update_experiment(
        cnxn, 
        experiment_id,
        {"end_time_utc": datetime.now(timezone.utc).isoformat()}
    )

    engine.stdin.write("quit\n")
    engine.stdin.flush()
    engine.wait(timeout=2)
    if stockfish is not None:
        stockfish.stdin.write("quit\n")
        stockfish.stdin.flush()
        stockfish.wait(timeout=2)

    #print("✅ All perft tests passed")


if __name__ == "__main__":
    main()
