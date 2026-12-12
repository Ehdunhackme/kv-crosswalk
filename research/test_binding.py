from types import SimpleNamespace
import unittest

from speculative_encoding.models import load_tokenizer

from research.binding import binding_example, registry
from research.needle_audit import UUID


class BindingTests(unittest.TestCase):
    def test_generated_associations(self):
        for name in ('qwen3-14b', 'ministral3-8b'):
            runner = SimpleNamespace(tt=load_tokenizer(name), target_name=name)
            seen = set()
            for dev in (False, True):
                for index in range(16):
                    doc, question, answer = registry(runner.tt, index, dev)
                    self.assertGreaterEqual(len(runner.tt.encode(doc, add_special_tokens=False)),
                                            (1024,3072,5120,8192)[index % 4])
                    ids = UUID.findall(doc)
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertFalse(seen.intersection(ids))
                    seen.update(ids)
                    key, = UUID.findall(question)
                    self.assertEqual(dict(zip(ids[::2], ids[1::2]))[key], answer)
                    text, tokens, start = binding_example(runner, 2 * index + 1, int(dev))
                    self.assertEqual(text, doc)
                    self.assertEqual(tokens[start+1:-1], runner.tt.encode(answer, add_special_tokens=False))
                    self.assertEqual(tokens[-1], runner.tt.eos_token_id)
