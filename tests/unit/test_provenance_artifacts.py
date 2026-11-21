"""Build provenance sidecars and bundled networks stay out of engine folders."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.etl import provenance  # noqa: E402


class ProvenanceArtifacts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.exe = self.root / "engines" / "prod" / "1.2.3.exe"
        self.exe.parent.mkdir(parents=True)
        self.exe.write_bytes(b"engine binary")

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_info_is_written_to_build_info_subfolder(self):
        provenance.write_build_info(self.exe, self.root, version="1.2.3")

        path = self.exe.parent / "build_info" / "1.2.3.exe.build.json"
        self.assertTrue(path.is_file())
        self.assertEqual(provenance.read_build_info(self.exe)["version"], "1.2.3")

    def test_reads_legacy_sidecar_beside_binary(self):
        record = {"binary_sha256": provenance.sha256_file(self.exe), "version": "legacy"}
        legacy_path = Path(f"{self.exe}.build.json")
        legacy_path.write_text(json.dumps(record), encoding="utf-8")

        self.assertEqual(provenance.read_build_info(self.exe), record)

    def test_ignores_stale_new_sidecar_and_uses_matching_legacy_sidecar(self):
        record = {"binary_sha256": provenance.sha256_file(self.exe), "version": "legacy"}
        new_path = provenance.build_info_path(self.exe)
        new_path.parent.mkdir()
        new_path.write_text(json.dumps({"binary_sha256": "stale"}), encoding="utf-8")
        Path(f"{self.exe}.build.json").write_text(json.dumps(record), encoding="utf-8")

        self.assertEqual(provenance.read_build_info(self.exe), record)

    def test_finds_bundled_network_in_nnue_subfolder(self):
        network = self.exe.parent / "nnue" / "1.2.3.nnue.bin"
        network.parent.mkdir()
        network.write_bytes(b"network")

        self.assertEqual(provenance._bundled_net_file(self.exe), network)

    def test_finds_legacy_bundled_network_beside_binary(self):
        network = self.exe.with_suffix(".nnue.bin")
        network.write_bytes(b"network")

        self.assertEqual(provenance._bundled_net_file(self.exe), network)


if __name__ == "__main__":
    unittest.main()
