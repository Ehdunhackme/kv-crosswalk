import importlib.util
from pathlib import Path
import unittest

from research.metrics import score_result


class RulerMetricsTests(unittest.TestCase):
    def test_metrics_match_official_aggregation(self):
        path = Path('vendor/ruler/scripts/eval/synthetic/constants.py')
        if not path.exists():
            self.skipTest('Pinned RULER checkout required')
        spec = importlib.util.spec_from_file_location('official_ruler_metrics', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        predictions = ['ALPHA, gamma', 'not present', 'BETA']
        references = [['alpha', 'beta', 'gamma'], ['missing'], ['beta', 'delta']]
        for metric, official in [('ruler_all', module.string_match_all), ('ruler_any', module.string_match_part)]:
            scores = [score_result(dict(metric=metric, refs=refs), prediction) for prediction, refs in zip(predictions, references)]
            self.assertEqual(round(100 * sum(scores) / len(scores), 2), official(predictions, references))


if __name__ == '__main__':
    unittest.main()
