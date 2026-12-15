import importlib.util
import tempfile
import unittest
from pathlib import Path


class V7TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name('train_v7.py')
        spec = importlib.util.spec_from_file_location('train_v7', path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_accuracy_selection_strictly_beats_baseline(self):
        self.assertEqual(self.module.select_model(.65, .65, 'v6', 'v7'), 'v6')
        self.assertEqual(self.module.select_model(.65, .651, 'v6', 'v7'), 'v7')

    def test_training_text_is_original_title(self):
        self.assertEqual(self.module.training_text({'标题': 'ＡＢＣ  Job', '规范化标题': 'abc job'}), 'ＡＢＣ  Job')

    def test_manifest_detects_changed_file(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp); target = root / 'x.csv'; target.write_text('a')
            manifest = {'files': {'x.csv': self.module.sha256(target)}, 'base_model': str(root), 'base_model_files': {}}
            self.module.verify_manifest(root, manifest, root)
            target.write_text('b')
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.module.verify_manifest(root, manifest, root)

    def test_test_lock_rejects_smoke_and_second_run(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError): self.module.acquire_test_lock(root, {'mode': 'smoke'})
            self.module.acquire_test_lock(root, {'mode': 'train'})
            with self.assertRaises(FileExistsError): self.module.acquire_test_lock(root, {'mode': 'train'})

    def test_half_epoch_schedule_uses_actual_training_rows(self):
        self.assertEqual(self.module.training_schedule(100, 16, 2, 1), (4, 4, 2))
        with self.assertRaises(ValueError): self.module.training_schedule(0, 16, 2, 1)


if __name__ == '__main__':
    unittest.main()
