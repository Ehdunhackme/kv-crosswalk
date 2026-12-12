import unittest
from direct.alignment import byte_spans, align
from direct.data import qa_score


class AlignmentTests(unittest.TestCase):
    def test_three_to_two(self):
        source = [(0, 2), (2, 6), (6, 14)]
        target = [(0, 2), (2, 14)]
        self.assertEqual(align(source, target, "pool"), [[(0, 1.0)], [(1, 1 / 3), (2, 2 / 3)]])
        self.assertEqual(align(source, target, "last"), [[(0, 1.0)], [(2, 1.0)]])

    def test_split_cannot_use_unfinished_source(self):
        for method in ("pool", "last"):
            rows = align([(0, 4), (4, 8)], [(0, 1), (1, 4), (4, 7), (7, 8)], method)
            self.assertEqual(rows, [[], [(0, 1.0)], [(0, 1.0)], [(1, 1.0)]])

    def test_codepoints_to_bytes(self):
        self.assertEqual(byte_spans("é港", [(0, 1), (1, 2)]), [(0, 2), (2, 5)])
        for offsets in ([(0, 1), (0, 1)], [(0, 1)], [(1, 2)]):
            with self.assertRaises(ValueError):
                byte_spans("XX", offsets)

    def test_scoring_aliases(self):
        self.assertEqual(qa_score("The Harbor.", ["harbor", "port"]), {"em": True, "f1": 1.0})
        self.assertAlmostEqual(qa_score("harbor entrance", ["harbor"])["f1"], 2 / 3)
