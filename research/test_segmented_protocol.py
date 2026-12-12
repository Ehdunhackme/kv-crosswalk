import tempfile
from pathlib import Path
import unittest

import torch
from safetensors.torch import save_file

from research.evaluate import Evaluator
from research.portable import Sender
from research.segment_runtime import SegmentTransfer
from research.segmented import SegmentEvaluator, SegmentSender, check_adapter


class SegmentedProtocolTests(unittest.TestCase):
    def test_sender_retains_source_only_loader_and_evaluator_retains_decoder(self):
        self.assertIs(SegmentSender.__init__, Sender.__init__)
        self.assertIs(SegmentSender.features, SegmentTransfer.features)
        self.assertIs(SegmentEvaluator.answer, Evaluator.answer)
        self.assertIs(SegmentEvaluator.features, SegmentTransfer.features)

    def test_unsupported_alignment_is_not_mislabeled_as_segment_pooling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'adapter.safetensors'
            for metadata in ({'method': 'group'}, {'method': 'group', 'joint_kv': 'true'}):
                save_file({'stub': torch.zeros(1)}, path, metadata=metadata)
                check_adapter(path)
            for metadata in ({'method': 'group', 'alignment': 'overlap'},
                             {'method': 'group', 'token_identity': 'receiver_first_layer'},
                             {'method': 'last'}):
                save_file({'stub': torch.zeros(1)}, path, metadata=metadata)
                with self.assertRaises(ValueError):
                    check_adapter(path)


if __name__ == '__main__':
    unittest.main()
