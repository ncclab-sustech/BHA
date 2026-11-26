"""No dataset selected means THINGS behaviour; registry names select NSD / TVSD."""
import os
import unittest

from bha.data import dataset_switch, tvsd


class DatasetSwitchTest(unittest.TestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in (
            dataset_switch.ENV_NAME, 'BHA_TVSD_CHANNELS', 'BHA_NSD_DATA', 'BHA_TVSD_TRAIN_CLASSES')}
        for name in self._saved:
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_default_is_things_with_meg_constants(self):
        self.assertIsNone(dataset_switch.active())
        self.assertIsNone(dataset_switch.ported())
        self.assertEqual(dataset_switch.apply_dataset('things-meg'), 'things-meg')
        self.assertIsNone(dataset_switch.ported())
        self.assertFalse(tvsd.is_tvsd())
        self.assertEqual((tvsd.train_classes(), tvsd.test_classes(), tvsd.test_repetitions()),
                         (1654, 200, 12))
        self.assertEqual((tvsd.num_channels(), tvsd.time_samples(), tvsd.expected_train_images()),
                         (271, 201, 19848))

    def test_tvsd_constants(self):
        dataset_switch.apply_dataset('tvsd')
        os.environ['BHA_TVSD_CHANNELS'] = '960'
        self.assertTrue(tvsd.is_tvsd())
        self.assertEqual((tvsd.test_classes(), tvsd.test_repetitions(), tvsd.time_samples()),
                         (100, 30, 5))
        self.assertEqual(tvsd.num_channels(), 960)
        self.assertEqual(tvsd.expected_train_images(), 1854 * 12)
        os.environ['BHA_TVSD_TRAIN_CLASSES'] = '1754'   # zero-shot split
        self.assertEqual(tvsd.expected_train_images(), 21048)

    def test_nsd_exports_data_root_and_rejects_unknown_names(self):
        self.assertEqual(dataset_switch.apply_dataset('nsd', data_root='staged'), 'nsd')
        self.assertEqual(os.environ['BHA_NSD_DATA'], 'staged')
        with self.assertRaises(ValueError):
            dataset_switch.apply_dataset('other')


if __name__ == '__main__':
    unittest.main()
