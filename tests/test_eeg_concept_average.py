import unittest

import torch

from bha.data.eeg_concept_average import EEGConceptAverageBatcher


class EEGConceptAverageBatcherTest(unittest.TestCase):
    def make_batcher(self):
        subjects, classes, conditions, repetitions = 2, 4, 3, 2
        total = subjects * classes * conditions * repetitions
        data = torch.arange(total, dtype=torch.float32).view(total, 1, 1)
        labels = torch.arange(classes).repeat_interleave(
            conditions * repetitions
        ).repeat(subjects)
        subject_ids = torch.arange(subjects).repeat_interleave(
            classes * conditions * repetitions
        )
        return EEGConceptAverageBatcher(
            data,
            labels,
            subject_ids,
            list(range(total)),
            num_classes=classes,
            conditions_per_class=conditions,
            repetitions_per_condition=repetitions,
            seed=9,
        )

    def test_k_at_most_conditions_uses_distinct_images(self):
        batch = self.make_batcher().sample(
            examples_per_concept=3, classes_per_batch=4
        )
        for images in batch.image_indices:
            self.assertEqual(images.unique().numel(), 3)
        self.assertEqual(batch.signals.shape, (4, 1, 1))

    def test_k_above_conditions_uses_all_images_then_repetitions(self):
        batch = self.make_batcher().sample(
            examples_per_concept=5, classes_per_batch=4
        )
        for images in batch.image_indices:
            self.assertEqual(images.unique().numel(), 3)
        self.assertEqual(batch.raw_indices.shape, (4, 5))

    def test_groups_are_subject_pure(self):
        batch = self.make_batcher().sample(
            examples_per_concept=4, classes_per_batch=6
        )
        for row, subject in zip(batch.raw_indices, batch.subject_ids):
            expected = self.make_batcher().subject_ids[row]
            self.assertTrue(torch.equal(expected, subject.expand_as(expected)))


if __name__ == "__main__":
    unittest.main()
