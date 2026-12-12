import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import summary
from common import check_run_config
from research.checkpoint_archive import digest
from research.soft_report import summarize, validate_repairs

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_resume_accepts_json_round_trip_and_preserves_original_config(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = {"seed": 42, "conditions": ("short", "archive")}
            check_run_config(folder, config)
            saved = (folder / "config.json").read_bytes()
            check_run_config(folder, config)
            with self.assertRaises(ValueError):
                check_run_config(folder, dict(config, seed=43))
            self.assertEqual((folder / "config.json").read_bytes(), saved)

    def test_pairs_stay_separate_across_boundary_groups(self):
        rows = []
        for group in ("aligned", "mismatched"):
            for index in range(2):
                rows.append(
                    {
                        "pair": 0,
                        "group": group,
                        "native": {"strict": True, "unique_id": True},
                        "translated": {
                            "strict": group == "aligned" or index == 0,
                            "unique_id": True,
                        },
                    }
                )
        groups = summary(rows, 0, 0)["groups"]
        self.assertEqual(groups["all"]["native"]["paired_both_strict"], 2)
        self.assertEqual(groups["all"]["translated"]["paired_both_strict"], 1)
        self.assertEqual(groups["mismatched"]["translated"]["strict_correct"], 1)

    def test_saved_pilot(self):
        data = json.loads((ROOT / "evidence/soft-v3.json").read_bytes())
        for direction, run in data["directions"].items():
            with self.subTest(direction=direction):
                cases = run["cases"]
                counts = run["pilot"]["counts"]
                for row in cases:
                    validate_repairs(row)
                self.assertEqual(summarize(cases, counts), run["summary"])
                with self.assertRaises(ValueError):
                    summarize(cases[:-1], counts)

    def test_figure_inputs(self):
        metadata = ROOT / "figures/research-v2/soft-provenance.json"
        for path, expected in json.loads(metadata.read_bytes())["inputs"].items():
            self.assertEqual(digest(ROOT / path), expected, path)
