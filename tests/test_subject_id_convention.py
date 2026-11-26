from types import SimpleNamespace
import unittest

import torch

from bha.models.encoders.brain_vit import BrainViT
from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.models.retrieval.group_moe import (
    BrainViTLatentMoE,
    subject_id_base_from_config,
    within_subject_one_based_ids_from_config,
)
from bha.training.retrieval.trainer import (
    evaluation_subjects,
    resolved_evaluation_protocol,
    subject_ids_for_batch,
)
from bha.training.reconstruction.semantic import (
    subject_ids_for_batch as reconstruction_subject_ids_for_batch,
)


class SubjectIdConventionTest(unittest.TestCase):
    def test_new_and_legacy_checkpoint_resolution(self):
        self.assertEqual(subject_id_base_from_config({"subject_id_base": 0}), 0)
        self.assertEqual(subject_id_base_from_config({"subject_id_base": 1}), 1)
        self.assertTrue(within_subject_one_based_ids_from_config({
            "evaluation_protocol": "within_subject",
            "modality": "eeg",
        }))
        self.assertFalse(within_subject_one_based_ids_from_config({
            "evaluation_protocol": "within_subject",
            "modality": "eeg",
            "subject_id_base": 0,
        }))
        self.assertFalse(within_subject_one_based_ids_from_config({
            "evaluation_protocol": "within_subject",
            "modality": "meg",
        }))

    def test_fresh_stage12_ids_are_zero_based_for_sub01_and_sub10(self):
        for subject, expected in (("sub-01", 0), ("sub-10", 9)):
            args = SimpleNamespace(
                disable_subject_token=False,
                train_subjects="",
                subject=subject,
                modality="eeg",
            )
            actual = subject_ids_for_batch(args, 3, "cpu")
            self.assertTrue(torch.equal(actual, torch.full((3,), expected)))

    def test_strict_loso_validation_is_token_free(self):
        args = SimpleNamespace(
            disable_subject_token=False,
            train_subjects="sub-02,sub-03",
            subject="sub-01",
            evaluation_protocol="strict_loso",
            train_subject_token_keep_prob=1.0,
        )
        actual = subject_ids_for_batch(
            args,
            2,
            "cpu",
            training=False,
            batch_subject_ids=torch.tensor([1, 2]),
        )
        self.assertIsNone(actual)

    def test_pooled_within_uses_true_batch_ids_at_validation(self):
        args = SimpleNamespace(
            disable_subject_token=False,
            train_subjects="sub-01,sub-10",
            subject="sub-01",
            evaluation_protocol="pooled_within",
            train_subject_token_keep_prob=1.0,
        )
        expected = torch.tensor([0, 9])
        actual = subject_ids_for_batch(
            args,
            2,
            "cpu",
            training=False,
            batch_subject_ids=expected,
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_pooled_within_test_falls_back_to_named_subject_id(self):
        args = SimpleNamespace(
            disable_subject_token=False,
            train_subjects="sub-01,sub-10",
            subject="sub-10",
            evaluation_protocol="pooled_within",
            train_subject_token_keep_prob=1.0,
        )
        actual = subject_ids_for_batch(args, 2, "cpu", training=False)
        self.assertTrue(torch.equal(actual, torch.full((2,), 9)))

    def test_pooled_subject_list_and_auto_protocol(self):
        pooled = SimpleNamespace(
            evaluation_protocol="pooled_within",
            train_subjects="sub-01,sub-02",
            eval_subjects="sub-01,sub-02",
            subject="sub-01",
        )
        self.assertEqual(resolved_evaluation_protocol(pooled), "pooled_within")
        self.assertEqual(evaluation_subjects(pooled), ["sub-01", "sub-02"])
        loso = SimpleNamespace(
            evaluation_protocol="auto",
            train_subjects="sub-02",
            eval_subjects="",
            subject="sub-01",
        )
        self.assertEqual(resolved_evaluation_protocol(loso), "strict_loso")

    def test_reconstruction_follows_checkpoint_base(self):
        for subject, expected in (("sub-01", 0), ("sub-10", 9)):
            args = SimpleNamespace(
                disable_subject_token=False,
                train_subjects="",
                subject=subject,
                subject_id_base=0,
            )
            actual = reconstruction_subject_ids_for_batch(args, 2, "cpu")
            self.assertTrue(torch.equal(actual, torch.full((2,), expected)))

    def test_stage0_stage1_forward_is_identical_for_boundary_subjects(self):
        torch.manual_seed(42)
        common = dict(
            num_channels=63,
            sequence_length=250,
            num_subjects=10,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="learned_id_plus_montage_rope_2d",
            readout_type="sensor_atms_canonical",
            temporal_position_encoding="dct_init",
            train_visual_probability=0.0,
        )
        stage0 = BrainViT(**common).eval()
        stage1 = BrainViTLatentMoE(
            expert_dims={"openclip": 1024},
            num_channels=common["num_channels"],
            sequence_length=common["sequence_length"],
            num_subjects=common["num_subjects"],
            num_queries=common["num_queries"],
            transformer_layers=common["transformer_layers"],
            electrode_position_encoding=common["electrode_position_encoding"],
            brainvit_readout=common["readout_type"],
            temporal_position_encoding=common["temporal_position_encoding"],
            train_visual_probability=common["train_visual_probability"],
            within_subject_one_based_ids=False,
        ).eval()
        stage1.brain.load_state_dict(stage0.state_dict(), strict=True)
        eeg = torch.randn(2, 63, 250)
        ids = torch.tensor([0, 9], dtype=torch.long)
        with torch.no_grad():
            expected = stage0(eeg, ids, montage_subject_ids=ids)
            actual = stage1.forward_brain(
                eeg, ids, montage_subject_ids=ids
            )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_task_specific_forward_uses_checkpoint_montage_convention(self):
        torch.manual_seed(43)
        common = dict(
            expert_dims={"openclip": 1024},
            num_channels=63,
            sequence_length=250,
            num_subjects=10,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="learned_id_plus_montage_rope_2d",
            brainvit_readout="sensor_atms_canonical",
            temporal_position_encoding="dct_init",
            train_visual_probability=0.0,
        )
        eeg = torch.randn(2, 63, 250)
        for one_based, ids in (
            (False, torch.tensor([0, 9], dtype=torch.long)),
            (True, torch.tensor([1, 10], dtype=torch.long)),
        ):
            retrieval = BrainViTLatentMoE(
                **common,
                within_subject_one_based_ids=one_based,
            ).eval()
            model = BrainViTTaskSpecificReconstruction(
                retrieval,
                openclip_readout_arch="context_native",
            ).eval()
            expected_montage = torch.tensor([0, 9], dtype=torch.long)
            self.assertTrue(torch.equal(
                model._within_subject_montage_ids(ids), expected_montage
            ))
            with torch.no_grad():
                expected = retrieval.forward_brain(
                    eeg, ids, montage_subject_ids=expected_montage
                )
                actual, _ = model.forward_retrieval(eeg, ids)
                context = model._context_tokens(eeg, ids)
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
            self.assertEqual(tuple(context.shape[:2]), (2, 64))


if __name__ == "__main__":
    unittest.main()
