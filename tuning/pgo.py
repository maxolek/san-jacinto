"""Build a GCC PGO engine, collect a self-play profile, rebuild, and run an SPRT.

The profile game is the instrumented build against an uninstrumented build of
the same source and network. Only one instrumented engine runs at a time so its
GCC profile counters are not written concurrently by multiple processes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOMAHAWK_ROOT = ROOT.parent / "tomahawk"
DEFAULT_BOOK = ROOT / "bin" / "opening_books" / "8moves_v3.pgn"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.fixed_match import Pairing, run_fixed_match  # noqa: E402
from utils.match_runner import EngineSpec, find_fastchess, tc_arguments  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tomahawk-root", type=Path, default=DEFAULT_TOMAHAWK_ROOT)
    parser.add_argument("--evalfile", type=Path, required=True,
                        help="compatible NNUE file to embed in each build")
    parser.add_argument("--baseline", type=Path,
                        help="optional existing engine for the final SPRT; defaults to the unprofiled build")
    parser.add_argument("--work-root", type=Path, default=ROOT / "logs" / "pgo_runs",
                        help="preserve build trees, profile counters, and run logs here")
    parser.add_argument("--compiler", default="g++", help="GCC C++ compiler (default: g++)")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--generator", help="optional CMake generator, e.g. Ninja")
    parser.add_argument("--build-jobs", type=int, help="parallel CMake build jobs")
    parser.add_argument("--small-net", action="store_true", help="build with Tomahawk's SMALL_NET option")
    parser.add_argument("--fastchess", help="fastchess executable; otherwise use San Jacinto's normal discovery")

    profile = parser.add_argument_group("PGO profile self-play")
    profile.add_argument(
        "--profile-pairs", type=int, default=1000,
        help="opening pairs to play (default: 1000)",
    )
    profile.add_argument("--profile-depth", type=int, default=12, help="fixed search depth per move (default: 12)")
    profile.add_argument("--profile-threads", type=int, default=4, help="engine threads during profile collection")
    profile.add_argument("--maxmoves", type=int, default=100, help="fastchess maximum game length")
    profile.add_argument("--book", type=Path, default=DEFAULT_BOOK, help="PGN/EPD opening book")
    profile.add_argument("--book-depth", type=int, default=16, help="opening plies from the book")
    profile.add_argument("--seed", type=int, help="opening shuffle seed")

    sprt = parser.add_argument_group("final SPRT")
    sprt.add_argument("--skip-sprt", action="store_true", help="build the final binary but do not test it")
    sprt.add_argument("--sprt-tc", default="10+0.1", help="SPRT time control (default: 10+0.1)")
    sprt.add_argument("--sprt-elo0", type=float, default=0.0)
    sprt.add_argument("--sprt-elo1", type=float, default=5.0)
    sprt.add_argument("--sprt-alpha", type=float, default=0.05)
    sprt.add_argument("--sprt-beta", type=float, default=0.05)
    sprt.add_argument("--sprt-max-games", type=int, default=1000)
    sprt.add_argument("--sprt-threads", type=int, default=4)
    sprt.add_argument("--sprt-concurrency", type=int,
                      help="concurrent games; omitted uses tests.sprt's normal CPU-aware default")
    sprt.add_argument("--sprt-store-db", action="store_true",
                      help="allow tests.sprt to upload results to the configured database")
    return parser


def cmake_configure_command(
    cmake: str,
    source: Path,
    build_dir: Path,
    compiler: str,
    version: str,
    evalfile: Path,
    *,
    small_net: bool = False,
    pgo_mode: str | None = None,
    generator: str | None = None,
) -> list[str]:
    command = [cmake, "-S", str(source), "-B", str(build_dir)]
    if generator:
        command.extend(["-G", generator])
    command.extend([
        "-DCMAKE_BUILD_TYPE=PROD",
        f"-DCMAKE_CXX_COMPILER={compiler}",
        f"-DVERSION={version}",
        f"-DEVALFILE={evalfile}",
        f"-DSMALL_NET={'ON' if small_net else 'OFF'}",
    ])

    if pgo_mode == "generate":
        compile_flags = "-fprofile-generate -fprofile-update=atomic"
        link_flags = "-fprofile-generate"
    elif pgo_mode == "use":
        compile_flags = "-fprofile-use -fprofile-correction"
        link_flags = "-fprofile-use"
    elif pgo_mode is None:
        compile_flags = ""
        link_flags = ""
    else:
        raise ValueError(f"unknown PGO mode: {pgo_mode}")

    command.extend([
        f"-DCMAKE_CXX_FLAGS:STRING={compile_flags}",
        f"-DCMAKE_EXE_LINKER_FLAGS:STRING={link_flags}",
    ])
    return command


def engine_binary(tomahawk_root: Path, version: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return tomahawk_root / "engines" / "prod" / f"{version}{suffix}"


def run_command(command: list[str], cwd: Path) -> None:
    print(f"\n[PGO] Running: {subprocess.list2cmdline(command) if os.name == 'nt' else ' '.join(command)}",
          flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def build_engine(args, build_dir: Path, version: str, pgo_mode: str | None) -> Path:
    configure = cmake_configure_command(
        args.cmake,
        args.tomahawk_root,
        build_dir,
        args.compiler,
        version,
        args.evalfile,
        small_net=args.small_net,
        pgo_mode=pgo_mode,
        generator=args.generator,
    )
    run_command(configure, ROOT)

    build = [args.cmake, "--build", str(build_dir), "--parallel"]
    if args.build_jobs is not None:
        build.append(str(args.build_jobs))
    run_command(build, ROOT)

    binary = engine_binary(args.tomahawk_root, version)
    if not binary.is_file():
        raise FileNotFoundError(f"CMake succeeded but expected engine binary is missing: {binary}")
    return binary


def sprt_command(args, candidate: Path, baseline: Path, results_dir: Path) -> list[str]:
    command = [
        sys.executable, "-m", "tests.sprt",
        "--engine-a", str(candidate),
        "--engine-b", str(baseline),
        "--tc", args.sprt_tc,
        "--elo0", str(args.sprt_elo0),
        "--elo1", str(args.sprt_elo1),
        "--alpha", str(args.sprt_alpha),
        "--beta", str(args.sprt_beta),
        "--max-games", str(args.sprt_max_games),
        "--threads-a", str(args.sprt_threads),
        "--threads-b", str(args.sprt_threads),
        "--book", str(args.book),
        "--book-depth", str(args.book_depth),
        "--results-dir", str(results_dir),
    ]
    if args.sprt_concurrency is not None:
        command.extend(["--concurrency", str(args.sprt_concurrency)])
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])
    if args.fastchess:
        command.extend(["--fastchess", args.fastchess])
    if not args.sprt_store_db:
        command.append("--no-db")
    return command


def validate_args(args, parser: argparse.ArgumentParser) -> str:
    tomahawk_root = args.tomahawk_root.resolve()
    evalfile = args.evalfile.resolve()
    book = args.book.resolve()
    args.tomahawk_root = tomahawk_root
    args.evalfile = evalfile
    args.book = book
    args.work_root = args.work_root.resolve()
    if not (tomahawk_root / "CMakeLists.txt").is_file():
        parser.error(f"not a Tomahawk CMake source directory: {tomahawk_root}")
    if not evalfile.is_file():
        parser.error(f"NNUE file does not exist: {evalfile}")
    if not book.is_file():
        parser.error(f"opening book does not exist: {book}")
    if args.baseline is not None:
        args.baseline = args.baseline.resolve()
        if not args.baseline.is_file():
            parser.error(f"baseline engine does not exist: {args.baseline}")
    if args.profile_pairs < 1 or args.profile_depth < 1 or args.profile_threads < 1:
        parser.error("profile pairs, depth, and threads must be positive")
    if args.maxmoves < 1 or args.book_depth < 1:
        parser.error("maxmoves and book depth must be positive")
    if args.build_jobs is not None and args.build_jobs < 1:
        parser.error("build jobs must be positive")
    if args.sprt_max_games < 2 or args.sprt_max_games % 2:
        parser.error("SPRT max games must be an even number of at least two")
    if args.sprt_threads < 1 or (args.sprt_concurrency is not None and args.sprt_concurrency < 1):
        parser.error("SPRT threads and concurrency must be positive")
    if args.sprt_elo0 >= args.sprt_elo1:
        parser.error("SPRT elo0 must be less than elo1")
    if not args.sprt_tc.strip():
        parser.error("SPRT time control must not be empty")
    if not (0 < args.sprt_alpha < 1 and 0 < args.sprt_beta < 1):
        parser.error("SPRT alpha and beta must be between zero and one")

    try:
        args.fastchess = find_fastchess(args.fastchess)
    except FileNotFoundError as error:
        parser.error(str(error))

    cmake = shutil.which(args.cmake)
    if cmake is None and Path(args.cmake).is_file():
        cmake = str(Path(args.cmake).resolve())
    if cmake is None:
        parser.error(f"CMake executable not found: {args.cmake}")
    args.cmake = cmake

    compiler = shutil.which(args.compiler)
    if compiler is None and Path(args.compiler).is_file():
        compiler = str(Path(args.compiler).resolve())
    if compiler is None:
        parser.error(f"C++ compiler not found: {args.compiler}")
    try:
        version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(f"could not query compiler {compiler}: {error}")
    banner = (version.stdout + version.stderr).lower()
    if "gcc" not in banner and "g++" not in banner:
        parser.error(f"GCC PGO flags are required; {compiler} does not identify as GCC")
    return compiler


def run_pipeline(args, compiler: str) -> tuple[Path, Path]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.work_root.resolve() / f"pgo_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    tomahawk_root = args.tomahawk_root.resolve()
    evalfile = args.evalfile.resolve()
    book_path = args.book.resolve()
    control_version = f"pgo_control_{run_id}"
    pgo_version = f"pgo_{run_id}"
    control_build_dir = run_dir / "control_build"
    pgo_build_dir = run_dir / "profile_build"

    metadata = {
        "run_id": run_id,
        "tomahawk_root": str(tomahawk_root),
        "evalfile": str(evalfile),
        "baseline": str(args.baseline.resolve()) if args.baseline else None,
        "compiler": compiler,
        "fastchess": args.fastchess,
        "small_net": args.small_net,
        "pgo_version": pgo_version,
        "control_version": control_version,
        "profile_pairs": args.profile_pairs,
        "profile_depth": args.profile_depth,
        "profile_threads": args.profile_threads,
        "maxmoves": args.maxmoves,
        "book": str(book_path),
        "book_depth": args.book_depth,
        "seed": args.seed,
        "sprt": {
            "baseline": str(args.baseline.resolve()) if args.baseline else "unprofiled control",
            "time_control": args.sprt_tc,
            "elo0": args.sprt_elo0,
            "elo1": args.sprt_elo1,
            "alpha": args.sprt_alpha,
            "beta": args.sprt_beta,
            "max_games": args.sprt_max_games,
            "threads": args.sprt_threads,
            "concurrency": args.sprt_concurrency,
            "database_upload": args.sprt_store_db,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[PGO] Run directory: {run_dir}")

    control_binary = build_engine(args, control_build_dir, control_version, pgo_mode=None)
    profile_binary = build_engine(args, pgo_build_dir, pgo_version, pgo_mode="generate")

    control_engine = EngineSpec.from_path("Control", str(control_binary), {"Threads": args.profile_threads})
    profile_engine = EngineSpec.from_path("PGO", str(profile_binary), {"Threads": args.profile_threads})
    profile_result = run_fixed_match(
        [Pairing(profile_engine, control_engine, args.profile_pairs, key="PGO profile self-play")],
        tc_args=tc_arguments(depth=args.profile_depth),
        results_dir=run_dir / "profile_selfplay",
        book=book_path,
        plies=args.book_depth,
        seed=args.seed,
        concurrency=1,
        threads=args.profile_threads,
        fastchess=args.fastchess,
        extra_args=["-maxmoves", str(args.maxmoves)],
        label="PGO SELFPLAY",
        time_control=f"depth={args.profile_depth}",
        meta={"profile_build": str(profile_binary), "control_build": str(control_binary)},
    )
    profile_pair = profile_result["pairings"]["PGO profile self-play"]
    if profile_result["error"] or not profile_pair["complete"]:
        raise RuntimeError(f"PGO profile self-play did not complete: {profile_result['error'] or profile_pair}")

    profile_files = list(pgo_build_dir.rglob("*.gcda"))
    if not profile_files:
        raise RuntimeError(
            f"self-play completed but GCC wrote no .gcda profile data under {pgo_build_dir}; "
            "check that the instrumented engine exited normally"
        )
    print(f"[PGO] Collected {len(profile_files)} GCC profile data files.")

    final_binary = build_engine(args, pgo_build_dir, pgo_version, pgo_mode="use")
    baseline = args.baseline.resolve() if args.baseline else control_binary
    print(f"[PGO] Final engine: {final_binary}")
    print(f"[PGO] SPRT baseline: {baseline}")

    if not args.skip_sprt:
        command = sprt_command(args, final_binary, baseline, run_dir / "sprt_results")
        run_command(command, ROOT)
    return final_binary, run_dir


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    compiler = validate_args(args, parser)
    args.compiler = compiler
    try:
        final_binary, run_dir = run_pipeline(args, compiler)
    except subprocess.CalledProcessError as error:
        print(f"[PGO] Command failed with exit code {error.returncode}: {error.cmd}", file=sys.stderr)
        return error.returncode or 1
    print(f"[PGO] Finished. Binary: {final_binary}\n[PGO] Artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
