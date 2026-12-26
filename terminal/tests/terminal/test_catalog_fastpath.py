"""Regression and parity tests for Catalog fast paths and Strata.setup_module caching."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli.launch.catalog import Catalog  # noqa: E402
from tests.terminal.launch_support import HW_12, Home  # noqa: E402


class CatalogFastPathParity(unittest.TestCase):
    def test_download_gb_for_matches_rows_and_honors_mocked_rows(self):
        with Home() as h:
            install = h.base / "install"
            cat = Catalog(root=install, hardware=HW_12)
            rows = cat.rows(HW_12)
            self.assertGreater(len(rows), 5)
            for r in rows:
                with self.subTest(family=r.family, model=r.model):
                    self.assertEqual(cat.download_gb_for(r.family, r.model), r.download_gb)
            self.assertEqual(cat.download_gb_for(None, "IQ3_S"), 0.0)
            self.assertEqual(cat.download_gb_for("qwen", "NO_SUCH_MODEL"), 0.0)

            fake_row = mock.Mock(family="qwen", model="IQ3_S", download_gb=123.4)
            with mock.patch.object(cat, "rows", return_value=[fake_row]):
                self.assertEqual(cat.download_gb_for("qwen", "IQ3_S"), 123.4)

    def test_apply_disk_fast_scan_matches_case_variants_and_partial_files(self):
        with Home() as h:
            install = h.base / "install"
            cat = Catalog(root=install, hardware=HW_12)
            data = cat.data_dir()
            # Mixed-case directory name ("Iq3_S") and partial weights (ignoring mmproj*.gguf)
            folder = data / "models" / "Iq3_S"
            folder.mkdir(parents=True)
            (folder / "part-00001.gguf").write_bytes(b"x" * 1000)
            (folder / "mmproj-BF16.gguf").write_bytes(b"y" * 5000)

            hw = {**HW_12, "disk_free_gb": 10.0}
            rows_fast = cat.rows(hw)
            iq3_fast = next(r for r in rows_fast if (r.family, r.model) == ("qwen", "IQ3_S"))
            self.assertEqual(iq3_fast.verdict, "disk")

            # Compare against unoptimized model_folder path via trivial wrapper patch
            orig_mf = Catalog.model_folder
            with mock.patch.object(cat, "model_folder", lambda base, fam, mod: orig_mf(cat, base, fam, mod)):
                rows_ref = cat.rows(hw)
            self.assertEqual(
                [(r.family, r.model, r.verdict, r.words, r.disk_need_gb, r.installed) for r in rows_fast],
                [(r.family, r.model, r.verdict, r.words, r.disk_need_gb, r.installed) for r in rows_ref],
            )

    def test_installed_config_scan_matches_installed_with_files_and_mock_override(self):
        with Home() as h:
            install = h.base / "install"
            cat = Catalog(root=install, hardware=HW_12)
            cfg_path = install / "strata-iq3_s.json"
            weights = h.base / "weights.gguf"
            weights.write_bytes(b"GGUF")
            cfg_path.write_text(json.dumps({"exe": str(h.base / "strata"), "args": ["--native", str(weights)]}), encoding="utf-8")

            rows_fast = cat.rows(HW_12)
            self.assertTrue(next(r for r in rows_fast if r.id == "iq3_s").installed)
            self.assertFalse(next(r for r in rows_fast if r.id == "q2_0").installed)

            # Removing weights marks it uninstalled in both fast and direct paths
            weights.unlink()
            rows_missing = cat.rows(HW_12)
            self.assertFalse(next(r for r in rows_missing if r.id == "iq3_s").installed)

            # Custom installed_config override bypasses single-pass scan cleanly
            with mock.patch.object(cat, "installed_config", lambda tag: cfg_path if tag == "q2_0" else None):
                with mock.patch.object(cat, "installed_with_files", lambda tag: tag == "q2_0"):
                    rows_patched = cat.rows(HW_12)
            self.assertTrue(next(r for r in rows_patched if r.id == "q2_0").installed)

    def test_setup_module_cache_reuses_without_feed_and_bypasses_when_feed_cache_exists(self):
        with Home() as h:
            install = h.base / "install"
            c1 = Catalog(root=install, hardware=HW_12)
            c2 = Catalog(root=install, hardware=HW_12)
            m1 = c1.strata.setup_module()
            m2 = c2.strata.setup_module()
            self.assertIsNotNone(m1)
            self.assertIs(m1, m2, "unchanged setup.py without feed-models.json should share cached module")

            # When an offline feed-models.json file exists, setup_module() must bypass the shared cache
            with tempfile.TemporaryDirectory() as comp:
                feed_file = Path(comp) / ".updates" / "feed-models.json"
                feed_file.parent.mkdir(parents=True)
                feed_file.write_text("{}", encoding="utf-8")
                with mock.patch.dict("os.environ", {"STRATA_COMPONENTS_DIR": comp, "STRATA_FEED_MODELS": "1"}):
                    c3 = Catalog(root=install, hardware=HW_12)
                    m3 = c3.strata.setup_module()
                    self.assertIsNotNone(m3)
                    self.assertIsNot(m3, m1, "presence of feed-models.json must load a fresh isolated setup module")


if __name__ == "__main__":
    unittest.main()
