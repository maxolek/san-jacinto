import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tuning import pgo  # noqa: E402


class CMakePgoFlags(unittest.TestCase):
    def command(self, mode, version="pgo_test"):
        return pgo.cmake_configure_command(
            "cmake",
            Path("tomahawk"),
            Path("build"),
            "g++",
            version,
            Path("network.bin"),
            pgo_mode=mode,
        )

    def test_generate_and_use_rebuild_keep_the_same_engine_version(self):
        generate = self.command("generate")
        use = self.command("use")
        self.assertIn("-DVERSION=pgo_test", generate)
        self.assertIn("-DVERSION=pgo_test", use)
        self.assertIn(
            "-DCMAKE_CXX_FLAGS:STRING=-fprofile-generate -fprofile-update=atomic", generate
        )
        self.assertIn("-DCMAKE_EXE_LINKER_FLAGS:STRING=-fprofile-generate", generate)
        self.assertIn(
            "-DCMAKE_CXX_FLAGS:STRING=-fprofile-use -fprofile-correction", use
        )
        self.assertIn("-DCMAKE_EXE_LINKER_FLAGS:STRING=-fprofile-use", use)

    def test_regular_control_build_has_no_pgo_instrumentation(self):
        command = self.command(None)
        self.assertIn("-DCMAKE_CXX_FLAGS:STRING=", command)
        self.assertIn("-DCMAKE_EXE_LINKER_FLAGS:STRING=", command)


class PgoDefaults(unittest.TestCase):
    def test_profile_defaults_to_a_broad_opening_sample(self):
        args = pgo.build_parser().parse_args(["--evalfile", "network.bin"])
        self.assertEqual(args.profile_pairs, 1000)

    def test_profile_and_sprt_both_default_to_four_threads(self):
        args = pgo.build_parser().parse_args(["--evalfile", "network.bin"])
        self.assertEqual(args.profile_threads, 4)
        self.assertEqual(args.sprt_threads, 4)


class SprtInvocation(unittest.TestCase):
    def test_sprt_defaults_to_no_database_and_uses_time_control(self):
        args = SimpleNamespace(
            sprt_tc="10+0.1",
            sprt_elo0=0,
            sprt_elo1=5,
            sprt_alpha=0.05,
            sprt_beta=0.05,
            sprt_max_games=1000,
            sprt_threads=1,
            sprt_concurrency=None,
            book=Path("openings.pgn"),
            book_depth=16,
            seed=7,
            fastchess=None,
            sprt_store_db=False,
        )
        command = pgo.sprt_command(args, Path("candidate.exe"), Path("baseline.exe"), Path("results"))
        self.assertIn("--tc", command)
        self.assertEqual(command[command.index("--tc") + 1], "10+0.1")
        self.assertIn("--no-db", command)
        self.assertIn("--seed", command)
        self.assertNotIn("--concurrency", command)


if __name__ == "__main__":
    unittest.main()
