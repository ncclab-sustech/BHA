import random
import unittest

import torch

from bha.data.things_eeg2 import EEGDataset, _uniform_exact_k_average


class ExactEEGAverageTest(unittest.TestCase):
    def setUp(self):
        self.data = torch.arange(8, dtype=torch.float32).view(8, 1, 1)

    def test_k1_preserves_the_indexed_repetition(self):
        actual = _uniform_exact_k_average(
            self.data, index=2, trials_per_condition=4, k=1
        )
        torch.testing.assert_close(actual, self.data[2])

    def test_k4_is_the_exact_same_image_mean(self):
        condition_sum = self.data[:4].sum(dim=0)
        actual = _uniform_exact_k_average(
            self.data,
            index=1,
            trials_per_condition=4,
            k=4,
            condition_sum=condition_sum,
        )
        torch.testing.assert_close(actual, self.data[:4].mean(dim=0))

    def test_k2_and_k3_never_cross_condition_boundary(self):
        for k in (2, 3):
            random.seed(9)
            actual = _uniform_exact_k_average(
                self.data,
                index=6,
                trials_per_condition=4,
                k=k,
                condition_sum=self.data[4:].sum(dim=0),
            )
            self.assertGreaterEqual(float(actual), 4.0)
            self.assertLessEqual(float(actual), 7.0)

    def test_validation_mask_is_disjoint_and_explicit(self):
        dataset = EEGDataset.__new__(EEGDataset)
        dataset.train = True
        dataset.custom_preprocess_v1 = False
        dataset.labels = torch.zeros(8, dtype=torch.long)
        dataset.data = self.data
        dataset.trials_per_condition = 4
        dataset.set_validation_average_indices([1, 5], 4)
        self.assertEqual(dataset._validation_average_mask.sum().item(), 2)
        self.assertTrue(dataset._validation_average_mask[1])
        self.assertTrue(dataset._validation_average_mask[5])
        self.assertEqual(dataset._validation_avg_repetitions_k, 4)


if __name__ == "__main__":
    unittest.main()
