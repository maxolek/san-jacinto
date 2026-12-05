import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests import sprt  # noqa: E402
from utils.match_runner import EngineSpec  # noqa: E402


class SprtThreadCounts(unittest.TestCase):
    def parse(self, *extra):
        return sprt.resolve_args(["--engine-a", "candidate", "--engine-b", "baseline", *extra])

    def test_shared_thread_count_remains_the_default(self):
        args = self.parse("--threads", "4")
        self.assertEqual(sprt.resolve_thread_counts(args, dict(args.params)), (4, 4))

    def test_side_specific_counts_allow_multithreaded_candidate_vs_single_threaded_baseline(self):
        args = self.parse("--threads-a", "8", "--threads-b", "1")
        counts = sprt.resolve_thread_counts(args, dict(args.params))
        self.assertEqual(counts, (8, 1))
        self.assertEqual(max(counts), 8)

    def test_one_side_can_override_the_shared_thread_count(self):
        args = self.parse("--threads", "4", "--threads-a", "1")
        self.assertEqual(sprt.resolve_thread_counts(args, dict(args.params)), (1, 4))

    def test_candidate_threads_parameter_remains_supported(self):
        args = self.parse("--threads", "1", "--param", "Threads=8")
        params = dict(args.params)
        self.assertEqual(sprt.resolve_thread_counts(args, params), (8, 1))
        self.assertNotIn("Threads", params)

    def test_side_thread_flag_and_candidate_threads_parameter_cannot_conflict(self):
        args = self.parse("--threads-a", "4", "--param", "Threads=8")
        with self.assertRaisesRegex(ValueError, "either --threads-a or candidate --param Threads"):
            sprt.resolve_thread_counts(args, dict(args.params))

    def test_thread_counts_must_be_positive(self):
        args = self.parse("--threads-b", "0")
        with self.assertRaisesRegex(ValueError, "thread counts must be positive"):
            sprt.resolve_thread_counts(args, dict(args.params))

    def test_multithreaded_binary_engines_are_checked_for_thread_support(self):
        engine = EngineSpec("Candidate", "engine.exe")
        with mock.patch.object(sprt, "_declared_threads", return_value=(True, 4)) as probe:
            sprt.require_threads(engine, 4)
        probe.assert_called_once_with(engine)

        with mock.patch.object(sprt, "_declared_threads", return_value=(True, 2)):
            with self.assertRaisesRegex(ValueError, "accepts at most Threads=2"):
                sprt.require_threads(engine, 4)


if __name__ == "__main__":
    unittest.main()
