import re
from types import SimpleNamespace
import unittest

from speculative_encoding.models import load_tokenizer

from research.copy_curriculum import example


class CopyCurriculumTests(unittest.TestCase):
    def test_ground_truth_survives_every_length_and_position(self):
        tokenizer = load_tokenizer('qwen3-14b')
        runner = SimpleNamespace(tt=tokenizer, target_name='qwen3-14b')
        documents = set()
        for namespace in (0, 1_000_000, 10_000_000):
            for update in range(9):
                text, continuation, begin = example(runner, 4 * update + 3, namespace)
                decoded = tokenizer.decode(continuation, skip_special_tokens=True)
                requested = re.search(r'for item ([A-Z]{7})\?', decoded).group(1)
                entries = re.findall(r'Item ([A-Z]{7}): access code ([A-Z0-9a-f-]+)\.', text)
                self.assertEqual(len(entries), len(dict(entries)))
                self.assertIn(requested, dict(entries))
                self.assertTrue(decoded.endswith(dict(entries)[requested]))
                self.assertGreaterEqual(len(tokenizer.encode(text, add_special_tokens=False)),
                                        (512, 2048, 8192)[update % 3])
                self.assertGreater(len(continuation), begin)
                self.assertNotIn(text, documents)
                documents.add(text)


if __name__ == '__main__':
    unittest.main()
