import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch

from research.anchor_repair import anchor, window, refresh
from research.identifier_repair import should_refresh


class AnchorRepairTests(unittest.TestCase):
    def test_structured_keys(self):
        self.assertTrue(should_refresh('Route code17X.', 'Locate code17X'))
        self.assertTrue(should_refresh('Route silver-lake.', 'Locate silver-lake'))
        self.assertFalse(should_refresh('The operating manual.', 'Which operating manual?'))
        self.assertFalse(should_refresh('Route code17X and code17X.', 'Locate code17X'))

    def test_identifiers_unicode_and_duplicates(self):
        text = '東京 one-unique-id, ABCDEF ABCDEF'
        self.assertEqual(anchor(text,'Where is ONE-unique-id?'),(3,16))
        self.assertIsNone(anchor(text,'Find ABCDEF'))
        self.assertIsNone(anchor(text,'What about London?'))

    def test_budget_and_positions(self):
        offsets = [(i,i+1) for i in range(200)]
        self.assertEqual(window(offsets,(0,10)),(0,128))
        self.assertEqual(window(offsets,(100,110)),(68,196))
        self.assertEqual(window(offsets,(180,200)),(72,200))
        self.assertIsNone(window(offsets,(0,150)))
        self.assertIsNone(window(offsets[:128],(0,10)))
        self.assertIsNone(window(offsets,None))

    def test_writes_only_the_selected_region_after_header(self):
        doc = 'x '*50+'example-key'+' y'*70
        def tokenize(text, **kwargs):
            return dict(input_ids=list(range(len(text))),offset_mapping=[(i,i+1) for i in range(len(text))])
        def forward(ids, positions, cache):
            self.assertEqual(ids.tolist(),list(range(68,196)))
            self.assertEqual(positions.tolist(),list(range(71,199)))
            keys = torch.ones(1,1,199,1)
            cache.layers = [SimpleNamespace(keys=keys,values=keys*2)]
        runner=SimpleNamespace(tt=tokenize, th=[1,2,3],dst=SimpleNamespace(device='cpu',forward=forward))
        prefix=torch.zeros(1,2,len(doc)+3,1,1)
        with patch('research.anchor_repair.cache_from_prefix',return_value=SimpleNamespace()) as build:
            region=refresh(runner,prefix,doc,'Find example-key')
            self.assertEqual(build.call_args.args[1].shape[2],71)
        self.assertEqual(region,(68,196))
        expected=torch.zeros_like(prefix)
        expected[0,0,71:199]=1
        expected[0,1,71:199]=2
        torch.testing.assert_close(prefix,expected)
