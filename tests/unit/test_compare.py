import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.compare import thread_runs_for  # noqa: E402


class CompareThreadDefaults(unittest.TestCase):
    def test_default_runs_only_single_threaded(self):
        self.assertEqual(
            thread_runs_for(None),
            [(1, "Single-threaded (1 thread)")],
        )

    def test_requested_thread_count_adds_an_smp_run(self):
        self.assertEqual(
            thread_runs_for(4),
            [
                (1, "Single-threaded (1 thread)"),
                (4, "Multi-threaded (4 threads)"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
