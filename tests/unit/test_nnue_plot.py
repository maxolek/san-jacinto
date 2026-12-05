import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "nnue"))

import plot  # noqa: E402


class PlotValidationLogs(unittest.TestCase):
    def test_tiered_validation_logs_load_as_distinct_series(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "net-100"
            checkpoint.mkdir()
            (checkpoint / "log.txt").write_text("100,0,0.500000\n", encoding="utf-8")
            (checkpoint / "val_log.txt").write_text("100,63,0.410000\n", encoding="utf-8")
            (checkpoint / "val_log_10m.txt").write_text("100,63,0.400000\n", encoding="utf-8")
            (checkpoint / "val_log_100m.txt").write_text("100,63,0.300000\n", encoding="utf-8")
            (checkpoint / "val_log_full.txt").write_text("100,63,0.200000\n", encoding="utf-8")

            series = plot.load_checkpoint_logs(temp_dir, batches_per_superbatch=64)

        self.assertEqual(series["val_10m"], [(100 + 63 / 64, 0.4)])
        self.assertEqual(series["val_100m"], [(100 + 63 / 64, 0.3)])
        self.assertEqual(series["val_full"], [(100 + 63 / 64, 0.2)])
        self.assertNotIn("val", series, "the compatibility log must not duplicate the 10M series")


if __name__ == "__main__":
    unittest.main()
