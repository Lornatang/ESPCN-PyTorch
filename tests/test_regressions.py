import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# TensorBoard is optional for these isolated CPU regression tests; keep the real package if present.
try:
    import torch.utils.tensorboard  # noqa: F401
except Exception:
    _tb = types.ModuleType('torch.utils.tensorboard')

    class _SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

    _tb.SummaryWriter = _SummaryWriter
    sys.modules['torch.utils.tensorboard'] = _tb
    torch.utils.tensorboard = _tb

import config
import train

_MISSING = object()


def set_attrs(obj, **attrs):
    old = {key: getattr(obj, key, _MISSING) for key in attrs}
    for key, value in attrs.items():
        setattr(obj, key, value)

    def restore():
        for key, value in old.items():
            if value is _MISSING:
                delattr(obj, key)
            else:
                setattr(obj, key, value)

    return restore


class PrepareDatasetTests(unittest.TestCase):
    def _run(self, images_dir, output_dir):
        command = [
            sys.executable,
            str(ROOT / 'scripts' / 'prepare_dataset.py'),
            '--images_dir', str(images_dir),
            '--output_dir', str(output_dir),
            '--image_size', '4',
            '--step', '2',
            '--num_workers', '1',
        ]
        return subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=120)

    def test_cli_uses_image_size_and_writes_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            images_dir = Path(tmp) / 'images'
            output_dir = Path(tmp) / 'output'
            images_dir.mkdir()
            image = np.zeros((6, 6, 3), dtype=np.uint8)
            image[..., 1] = 128
            self.assertTrue(cv2.imwrite(str(images_dir / 'sample.png'), image))

            result = self._run(images_dir, output_dir)
            self.assertEqual(result.returncode, 0, f'stdout={result.stdout}\nstderr={result.stderr}')
            self.assertEqual(len(list(output_dir.glob('sample_*.png'))), 4)

    def test_worker_exception_is_propagated(self):
        with tempfile.TemporaryDirectory() as tmp:
            images_dir = Path(tmp) / 'images'
            output_dir = Path(tmp) / 'output'
            images_dir.mkdir()
            image = np.zeros((6, 6, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(images_dir / 'good.png'), image))
            (images_dir / 'broken.png').write_bytes(b'not an image')

            result = self._run(images_dir, output_dir)
            self.assertNotEqual(result.returncode, 0, f'stdout={result.stdout}\nstderr={result.stderr}')
            self.assertIn('AttributeError', result.stderr)


class SchedulerCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        restore = set_attrs(
            config,
            device=torch.device('cpu'),
            exp_name='ESPCN_test',
            epochs=1,
            resume_model_weights_path='',
            pretrained_model_weights_path='',
            lr_scheduler_milestones=[2],
            lr_scheduler_gamma=0.1,
            model_lr=0.01,
        )
        self.addCleanup(restore)
        self.prefetchers = (object(), object())
        patcher = mock.patch.object(train, 'load_dataset', lambda: self.prefetchers)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(train, 'train', lambda *args, **kwargs: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_checkpoint_contains_scheduler_state(self):
        patcher = mock.patch.object(train, 'validate', lambda *args, **kwargs: (30.0, 0.9))
        patcher.start()
        self.addCleanup(patcher.stop)

        train.main()

        checkpoint = torch.load('samples/ESPCN_test/g_epoch_1.pth.tar', map_location='cpu', weights_only=False)
        self.assertIn('scheduler', checkpoint)
        self.assertEqual(checkpoint['scheduler']['last_epoch'], 1)

    def test_resume_restores_scheduler_lr(self):
        model = train.build_model()
        optimizer = train.define_optimizer(model)
        scheduler = train.define_scheduler(optimizer)
        scheduler.step()  # Complete epoch 0: last_epoch is now 1.
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 0.01)
        torch.save(
            {
                'epoch': 1,
                'best_psnr': 30.0,
                'best_ssim': 0.9,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            },
            'resume.pth.tar',
        )
        config.resume_model_weights_path = os.path.abspath('resume.pth.tar')
        config.epochs = 2
        patcher = mock.patch.object(train, 'validate', lambda *args, **kwargs: (30.0, 0.9))
        patcher.start()
        self.addCleanup(patcher.stop)

        train.main()

        checkpoint = torch.load('samples/ESPCN_test/g_epoch_2.pth.tar', map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['scheduler']['last_epoch'], 2)
        self.assertAlmostEqual(checkpoint['optimizer']['param_groups'][0]['lr'], 0.001)


if __name__ == '__main__':
    unittest.main(verbosity=2)
