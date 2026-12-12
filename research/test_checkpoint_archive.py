from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

from research.checkpoint_archive import capture


class CheckpointArchiveTests(unittest.TestCase):
    def test_atomic_replacement_preserves_old_selected_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in (64, 128):
                temporary = root / 'best.tmp'
                save_file({'w': torch.tensor([float(step)])}, temporary,
                          metadata={'training_steps': str(step)})
                temporary.replace(root / 'best.safetensors')
                record = capture(root)
                self.assertEqual(record['step'], step)
                self.assertIsNone(capture(root))
            self.assertEqual(load_file(root / 'selected-checkpoints/0064.safetensors')['w'].item(), 64.)
            self.assertEqual(load_file(root / 'selected-checkpoints/0128.safetensors')['w'].item(), 128.)

    def test_recovers_metadata_after_interrupted_hashing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file({'w': torch.ones(2)}, root / 'best.safetensors', metadata={'training_steps': '64'})
            capture(root)
            (root / 'selected-checkpoints/0064.json').unlink()
            self.assertEqual(capture(root)['step'], 64)
            self.assertTrue((root / 'selected-checkpoints/0064.json').exists())


if __name__ == '__main__':
    unittest.main()
