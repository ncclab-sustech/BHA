"""Recorded run paths are re-pointed: option, then registry below the data root, then recorded."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bha.evaluation.retrieval import locate
from bha.pipelines import datasets


class RelocateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._manifest = os.environ.pop('BHA_OPENCLIP_MANIFEST', None)
        self._dataset = os.environ.pop('BHA_DATASET', None)

    def tearDown(self):
        self._tmp.cleanup()
        for name, value in (('BHA_OPENCLIP_MANIFEST', self._manifest), ('BHA_DATASET', self._dataset)):
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value

    def recorded(self, root):
        """A within-subject THINGS-EEG2 configuration whose inputs lie below ``root``."""
        paths = datasets.get_dataset('things-eeg2').paths('within', 'sub-01', root)
        return dict(modality='eeg', subject='sub-01', evaluation_protocol='within_subject',
                    data_root=str(paths.data), test_images=str(paths.test_images),
                    openclip_test=str(paths.openclip_test), dfn_test=str(paths.dfn_test), vae_test=None,
                    init_checkpoint='old/run/best.pth', init_shared_visual_projector='old/run/patch_proj.pth')

    def create(self, config):
        for key in ('data_root', 'test_images', 'openclip_test', 'dfn_test'):
            Path(config[key]).mkdir(parents=True, exist_ok=True)

    def test_explicit_data_root_wins(self):
        old, here, option = self.tmp / 'old', self.tmp / 'here', self.tmp / 'option'
        self.create(self.recorded(old))
        self.create(self.recorded(here))
        with mock.patch.object(datasets, 'DATA_ROOT', here):
            out = locate.relocate(self.recorded(old), data_root=option, verbose=False)
        self.assertEqual(out, {**self.recorded(option), 'init_checkpoint': 'old/run/best.pth',
                               'init_shared_visual_projector': 'old/run/patch_proj.pth'})

    def test_registry_before_recorded_and_recorded_only_if_present(self):
        old, here = self.tmp / 'old', self.tmp / 'here'
        self.create(self.recorded(old))
        with mock.patch.object(datasets, 'DATA_ROOT', here):
            self.assertEqual(locate.relocate(self.recorded(old), verbose=False)['data_root'],
                             self.recorded(old)['data_root'])           # nothing below the data root
            self.create(self.recorded(here))
            out = locate.relocate(self.recorded(old), verbose=False)
            self.assertEqual(out['data_root'], self.recorded(here)['data_root'])
            self.assertEqual(out['dfn_test'], self.recorded(here)['dfn_test'])
            with self.assertRaises(FileNotFoundError):
                locate.relocate(self.recorded(self.tmp / 'gone'), data_root=None, verbose=False,
                                dataset='things-meg')                    # neither location exists

    def test_stage1_weights_next_to_the_stage_directory(self):
        cell = self.tmp / 'seed42/within/sub-01'
        models = cell / 'stage1/models'
        models.mkdir(parents=True)
        (cell / 'stage2').mkdir()
        (models / 'best.pth').write_bytes(b'')
        (models / 'patch_proj.pth').write_bytes(b'')
        config = self.recorded(self.tmp / 'data')
        out = locate.relocate(config, stage_dir=cell / 'stage2', data_root=self.tmp / 'data', verbose=False)
        self.assertEqual(Path(out['init_checkpoint']), (models / 'best.pth').resolve())
        self.assertEqual(Path(out['init_shared_visual_projector']), (models / 'patch_proj.pth').resolve())
        # a three-stage step starts from the previous step, which is not the Stage-1 file
        config['init_checkpoint'] = 'old/anchor/best_raw_top1.pt'
        out = locate.relocate(config, stage_dir=cell / 'stage2', data_root=self.tmp / 'data', verbose=False)
        self.assertEqual(out['init_checkpoint'], 'old/anchor/best_raw_top1.pt')

    def test_cache_manifest_of_another_machine_is_dropped(self):
        config = dict(self.recorded(self.tmp / 'data'),
                      openclip_cache_manifest=dict(path='old/openclip_manifest.json', sha256='0'))
        out = locate.relocate(config, data_root=self.tmp / 'data', verbose=False)
        self.assertNotIn('openclip_cache_manifest', out)
        self.assertIn('openclip_cache_manifest', config)                 # the input is not modified


if __name__ == '__main__':
    unittest.main()
