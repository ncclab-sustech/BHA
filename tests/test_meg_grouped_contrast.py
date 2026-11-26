import unittest

import torch

from bha.data.meg_grouped_contrast import (
    ClassGroupedBatchSampler,
    first_k_per_group_mask,
    grouped_mean,
    grouped_prototype_clip_loss,
    multipositive_symmetric_clip_loss,
    subject_class_group_ids,
)


def test_grouped_mean_averages_arbitrary_feature_axes():
    values = torch.tensor(
        [[[1.0, 3.0]], [[3.0, 5.0]], [[10.0, 14.0]], [[14.0, 18.0]]]
    )
    labels = torch.tensor([4, 4, 9, 9])

    means, unique, inverse, counts = grouped_mean(values, labels)

    assert torch.equal(unique, torch.tensor([4, 9]))
    assert torch.equal(inverse, torch.tensor([0, 0, 1, 1]))
    assert torch.equal(counts, torch.tensor([2.0, 2.0]))
    assert torch.equal(
        means, torch.tensor([[[2.0, 4.0]], [[12.0, 16.0]]])
    )


class GroupedMEGContrastTest(unittest.TestCase):
    def test_first_k_mask_isolates_main_and_average_branches(self):
        group_ids = torch.arange(3).repeat_interleave(8)
        mask = first_k_per_group_mask(group_ids, 4)
        selected = group_ids[mask]
        unique, counts = selected.unique(return_counts=True)
        self.assertEqual(unique.numel(), 3)
        self.assertTrue(torch.equal(counts, torch.full_like(counts, 4)))
        self.assertEqual(mask.sum().item(), 12)

    def test_sampler_round_override_fixes_epoch_updates(self):
        labels = torch.arange(8).repeat_interleave(12)
        sampler = ClassGroupedBatchSampler(
            labels,
            examples_per_class=6,
            classes_per_batch=4,
            seed=5,
            rounds_per_epoch=3,
        )
        self.assertEqual(len(sampler), 6)
        for batch in sampler:
            _, counts = labels[batch].unique(return_counts=True)
            self.assertTrue(torch.equal(counts, torch.full_like(counts, 6)))

    def test_round_stride_rotates_fixed_main_rows_under_k12(self):
        labels = torch.arange(4).repeat_interleave(12)
        sampler = ClassGroupedBatchSampler(
            labels,
            examples_per_class=12,
            classes_per_batch=4,
            seed=13,
            rounds_per_epoch=3,
            round_stride=4,
        )
        batches = list(sampler)
        selected_for_class_zero = []
        for batch in batches:
            class_zero_rows = [index for index in batch if labels[index] == 0]
            selected_for_class_zero.extend(class_zero_rows[:4])
        self.assertEqual(len(set(selected_for_class_zero)), 12)

    def test_subject_class_groups_never_mix_subjects(self):
        classes = torch.arange(6).repeat_interleave(24)
        subjects = torch.arange(3).repeat_interleave(8).repeat(6)
        group_ids = subject_class_group_ids(classes, subjects)
        sampler = ClassGroupedBatchSampler(
            group_ids,
            examples_per_class=4,
            classes_per_batch=6,
            seed=7,
        )
        for batch in sampler:
            selected_groups = group_ids[batch]
            _, counts = selected_groups.unique(return_counts=True)
            self.assertTrue(torch.equal(counts, torch.full_like(counts, 4)))
            for group_id in selected_groups.unique():
                selected = torch.tensor(batch)[selected_groups == group_id]
                self.assertEqual(subjects[selected].unique().numel(), 1)
                self.assertEqual(classes[selected].unique().numel(), 1)

    def test_sampler_produces_exact_k_by_r_batches(self):
        labels = torch.arange(10).repeat_interleave(12)
        sampler = ClassGroupedBatchSampler(
            labels,
            examples_per_class=4,
            classes_per_batch=5,
            seed=3,
        )
        batches = list(sampler)
        self.assertEqual(len(batches), 6)
        for batch in batches:
            selected = labels[batch]
            unique, counts = selected.unique(return_counts=True)
            self.assertEqual(unique.numel(), 5)
            self.assertTrue(torch.equal(counts, torch.full_like(counts, 4)))

    def test_sampler_is_reproducible_but_changes_across_epochs(self):
        labels = torch.arange(8).repeat_interleave(8)
        first = ClassGroupedBatchSampler(
            labels, examples_per_class=4, classes_per_batch=4, seed=11
        )
        second = ClassGroupedBatchSampler(
            labels, examples_per_class=4, classes_per_batch=4, seed=11
        )
        epoch_one = list(first)
        self.assertEqual(epoch_one, list(second))
        self.assertNotEqual(epoch_one, list(first))

    def test_multipositive_loss_rewards_any_same_class_target(self):
        labels = torch.tensor([0, 0, 1, 1])
        targets = torch.eye(4)
        # Swap targets only inside each class. Multi-positive loss should see
        # this as equally correct, unlike diagonal-only CLIP.
        swapped = targets[[1, 0, 3, 2]]
        scale = torch.tensor(10.0)
        aligned = multipositive_symmetric_clip_loss(
            targets, targets, labels, scale
        )
        within_class_swapped = multipositive_symmetric_clip_loss(
            swapped, targets, labels, scale
        )
        torch.testing.assert_close(aligned, within_class_swapped)

    def test_loss_backpropagates(self):
        query = torch.randn(12, 16, requires_grad=True)
        target = torch.randn(12, 16)
        labels = torch.arange(3).repeat_interleave(4)
        scale = torch.tensor(8.0, requires_grad=True)
        loss = multipositive_symmetric_clip_loss(
            query, target, labels, scale
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(scale.grad)

    def test_supervised_contrastive_and_prototype_modes_backpropagate(self):
        labels = torch.arange(3).repeat_interleave(4)
        target = torch.randn(12, 16)
        for mode in ("mean_logprob", "prototype"):
            with self.subTest(mode=mode):
                query = torch.randn(12, 16, requires_grad=True)
                scale = torch.tensor(8.0, requires_grad=True)
                if mode == "prototype":
                    loss = grouped_prototype_clip_loss(
                        query, target, labels, scale
                    )
                else:
                    loss = multipositive_symmetric_clip_loss(
                        query,
                        target,
                        labels,
                        scale,
                        positive_mode=mode,
                    )
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNotNone(query.grad)
                self.assertIsNotNone(scale.grad)

    def test_unique_label_validation_reduces_to_paired_clip(self):
        query = torch.randn(13, 17)
        target = torch.randn(13, 17)
        labels = torch.arange(13)
        scale = torch.tensor(7.0)
        q = torch.nn.functional.normalize(query, dim=-1)
        t = torch.nn.functional.normalize(target, dim=-1)
        logits = scale * q @ t.T
        targets = torch.arange(logits.shape[0])
        paired = 0.5 * (
            torch.nn.functional.cross_entropy(logits, targets)
            + torch.nn.functional.cross_entropy(logits.T, targets)
        )
        for mode in ("logsumexp", "mean_logprob"):
            with self.subTest(mode=mode):
                actual = multipositive_symmetric_clip_loss(
                    query, target, labels, scale, positive_mode=mode
                )
                torch.testing.assert_close(actual, paired)
        prototype = grouped_prototype_clip_loss(
            query, target, labels, scale
        )
        torch.testing.assert_close(prototype, paired)


if __name__ == "__main__":
    unittest.main()
