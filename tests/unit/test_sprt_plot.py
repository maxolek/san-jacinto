"""SPRT live-plot windows close after their final snapshot is saved."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.sprt_plot import LivePlotter  # noqa: E402


class SprtPlotWindow(unittest.TestCase):
    def test_close_closes_the_plot_figure(self):
        plotter = LivePlotter.__new__(LivePlotter)
        plotter.plt = Mock()
        plotter.fig = object()

        plotter.close()

        plotter.plt.close.assert_called_once_with(plotter.fig)


if __name__ == "__main__":
    unittest.main()
