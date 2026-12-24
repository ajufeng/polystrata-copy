"""Tests for model-quant Decision Mode calibration registry and calibrate_decision.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = TERMINAL_DIR / "tools"
for _p in (str(TERMINAL_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_decision as cal_cli  # noqa: E402
from serve import decision_calibration as dcal  # noqa: E402


class CalibrationRegistryTests(unittest.TestCase):
    def test_shipped_qwen4_iq3s_default_and_cold_q2(self):
        gguf = r"C:\Users\ASUS\.simplexai\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
        p_def = dcal.resolve_calibration("qwen4-35b-a3b-gsq-rco-iq3_s", ["--model", gguf])
        self.assertIsNotNone(p_def)
        self.assertTrue(p_def.calibrated)
        self.assertEqual(p_def.variant, "default")
        self.assertAlmostEqual(p_def.temperature, 1.1313)
        self.assertFalse(p_def.fast.balanced)
        self.assertEqual(p_def.fast.adaptive_margin, 0.0)
        self.assertTrue(p_def.standard.balanced)
        self.assertEqual(p_def.standard.adaptive_margin, 3.5)

        p_q2 = dcal.resolve_calibration("qwen4-35b-a3b-gsq-rco-iq3_s", ["--model", gguf, "--cold-q2-lut"])
        self.assertIsNotNone(p_q2)
        self.assertEqual(p_q2.variant, "cold_q2")
        self.assertAlmostEqual(p_q2.temperature, 1.1129)
        self.assertEqual(p_q2.standard.adaptive_margin, 4.5)

    def test_rejects_uncalibrated_quant_even_with_aliased_model_id(self):
        # Different quant GGUFs MUST NOT inherit IQ3_S's calibrated entry via a reused alias.
        for other_gguf in (
            "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "/models/Qwen4-35B-A3B-Q2_0-00001-of-00002.gguf",
            "/models/Gemma-4-26B-A4B-Q3_K_M.gguf",
        ):
            self.assertIsNone(
                dcal.resolve_calibration("qwen4-35b-a3b-gsq-rco-iq3_s", ["--model", other_gguf]),
                f"unexpected calibration match for {other_gguf}",
            )
        self.assertIsNone(dcal.resolve_calibration("unknown-model", []))

    def test_rejects_missing_runtime_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "cal.json"
            reg.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "prompt_format": "num_bracket_en",
                        "entries": {
                            "demo-q4": {
                                "match": {"model_ids": ["demo-q4"], "gguf_globs": ["Demo-Q4*.gguf"]},
                                "variants": {
                                    "default": {
                                        "temperature": 1.1,
                                        "fast": {"balanced": False, "adaptive_margin": 0.0, "threshold": 0.85},
                                        "standard": {"balanced": True, "adaptive_margin": 3.0, "threshold": 0.85},
                                    }
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(dcal.resolve_calibration("demo-q4", ["--model", "Demo-Q4.gguf"], path=reg))
            self.assertIsNone(
                dcal.resolve_calibration("demo-q4", ["--model", "Demo-Q4.gguf", "--cold-q2-lut"], path=reg)
            )


class CalibrationFitTests(unittest.TestCase):
    def test_fit_from_rows_and_write_registry_roundtrip(self):
        screens = cal_cli.build_screens()
        self.assertEqual(len(screens), 16)
        self.assertEqual(sum(len(t) for _, sp, _, t in screens if sp == "dev"), 50)
        self.assertEqual(sum(len(t) for _, sp, _, t in screens if sp == "holdout"), 48)

        # Build clean synthetic trials covering all 16 pages (50 dev + 48 holdout)
        rows = []
        for idx, split, screen, tasks in screens:
            opts = list(screen.options().keys())
            for q_idx, (goal, exp) in enumerate(tasks):
                gold = exp if isinstance(exp, str) else f"t{exp}"
                # Include a few overconfident errors on Dev so optimal NLL temperature T > 1.0
                logits_f = {k: (8.0 if k == gold else 2.0) for k in opts}
                logits_r = {k: (8.5 if k == gold else 2.0) for k in opts}
                if q_idx == 2:
                    # Borderline sample corrected by reverse pass
                    other = next(k for k in opts if k != gold)
                    logits_f[other] = 7.2
                elif split == "dev" and idx in (0, 3, 6) and q_idx == 4:
                    other = next(k for k in opts if k != gold)
                    logits_f[other] = 10.0
                    logits_f[gold] = 5.0
                rows.append(
                    {
                        "id": f"P{idx:02d}-Q{q_idx:02d}",
                        "split": split,
                        "page": idx,
                        "app": screen.app,
                        "goal": goal,
                        "gold": gold,
                        "warm_fwd": {"logits": logits_f, "margin_logit": cal_cli.lmargin(logits_f), "ms": 150.0},
                        "cold_fwd": {"logits": logits_f, "margin_logit": cal_cli.lmargin(logits_f), "ms": 600.0},
                        "warm_rev": {"logits": logits_r, "margin_logit": cal_cli.lmargin(logits_r), "ms": 150.0},
                        "warm_postchat": {"logits": logits_f, "margin_logit": cal_cli.lmargin(logits_f), "ms": 150.0},
                    }
                )

        summary = cal_cli.fit_from_rows(rows, "demo-q4")
        self.assertGreater(summary["temperature"], 0.25)
        self.assertIn(summary["standard_adaptive_margin"], cal_cli.TAU_GRID)
        self.assertEqual(summary["standard"]["holdout"]["n"], 48)
        self.assertEqual(summary["standard"]["holdout"]["at450_ok"], 48)
        self.assertEqual(summary["standard"]["all_wc_gated_flips"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "ax_trials.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
            )
            reg_path = Path(tmp) / "reg.json"
            ns = type(
                "NS",
                (),
                {
                    "input": run_dir,
                    "model_id": "demo-q4",
                    "model_family": "demo",
                    "quantization": "Q4_K_M",
                    "variant": "default",
                    "threshold": 0.85,
                    "gguf_glob": ["Demo-Q4_K_M*.gguf"],
                    "gguf_sha256": [],
                    "hardware": "unit-test",
                    "engine_commit": "test",
                    "write_registry": reg_path,
                },
            )()
            cal_cli.cmd_fit(ns)
            resolved = dcal.resolve_calibration("demo-q4", ["--model", "Demo-Q4_K_M.gguf"], path=reg_path)
            self.assertIsNotNone(resolved)
            self.assertAlmostEqual(resolved.temperature, summary["temperature"])
            self.assertEqual(resolved.standard.adaptive_margin, summary["standard_adaptive_margin"])


if __name__ == "__main__":
    unittest.main()
