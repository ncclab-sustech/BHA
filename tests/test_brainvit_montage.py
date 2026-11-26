"""Regression tests for canonical THINGS-EEG2 montage-aware BrainViT."""

from __future__ import annotations

import unittest

import torch

from bha.models.encoders.brain_vit import BrainViT
from bha.models.retrieval.group_moe import BrainViTLatentMoE
from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
    LastTransformerLayerLoRA,
    OpenCLIPContextNativeAdapter,
)
from bha.data.eeg_montage import (
    THINGS_EEG2_CAPTRAK_XYZ_METERS,
    THINGS_EEG2_CHANNELS,
    THINGS_EEG2_MONTAGE_XY,
    THINGS_EEG2_POSTERIOR_CHANNELS,
    THINGS_EEG2_SUBJECTS,
    THINGS_EEG2_SUBJECT_MONTAGE_XY,
    MontageRoPE2D,
    assert_things_eeg2_channel_order,
    nemar_electrodes_url,
)


class ThingsEEG2MontageTest(unittest.TestCase):
    def test_canonical_ids_and_public_coordinates(self) -> None:
        self.assertEqual(len(THINGS_EEG2_CHANNELS), 63)
        self.assertEqual(
            THINGS_EEG2_CHANNELS[46:63], THINGS_EEG2_POSTERIOR_CHANNELS
        )
        self.assertEqual(THINGS_EEG2_CHANNELS[46], "P7")
        self.assertEqual(THINGS_EEG2_CHANNELS[62], "O2")
        self.assertAlmostEqual(THINGS_EEG2_CAPTRAK_XYZ_METERS[60][0], -0.0315735653)
        self.assertAlmostEqual(THINGS_EEG2_CAPTRAK_XYZ_METERS[61][1], -0.0827829904)
        self.assertTrue(torch.allclose(THINGS_EEG2_MONTAGE_XY.mean(0), torch.zeros(2), atol=1e-6))
        self.assertEqual(THINGS_EEG2_SUBJECTS[0], "sub-01")
        self.assertEqual(THINGS_EEG2_SUBJECTS[-1], "sub-10")
        self.assertEqual(
            tuple(THINGS_EEG2_SUBJECT_MONTAGE_XY.shape), (10, 63, 2)
        )
        # NEMAR currently repeats the same XYZ table for all subjects.  Keep
        # that source fact explicit while preserving the subject axis.
        self.assertTrue(
            torch.equal(
                THINGS_EEG2_SUBJECT_MONTAGE_XY[0],
                THINGS_EEG2_SUBJECT_MONTAGE_XY[9],
            )
        )
        self.assertIn(
            "sub-10_ses-04_space-CapTrak_electrodes.tsv",
            nemar_electrodes_url("sub-10", session=4),
        )

    def test_channel_gate_fails_closed(self) -> None:
        assert_things_eeg2_channel_order(THINGS_EEG2_CHANNELS)
        wrong = list(THINGS_EEG2_CHANNELS)
        wrong[46], wrong[47] = wrong[47], wrong[46]
        with self.assertRaisesRegex(RuntimeError, "canonical 63-channel gate failed"):
            assert_things_eeg2_channel_order(wrong)

    def test_rope_dot_product_is_translation_invariant(self) -> None:
        torch.manual_seed(1)
        rope = MontageRoPE2D(head_dim=62)
        q = torch.randn(1, 2, 4, 62)
        k = torch.randn(1, 2, 4, 62)
        positions = torch.tensor([[-1.0, 2.0], [3.0, -2.0]])
        translated = positions + torch.tensor([7.0, -11.0])
        q1, k1 = rope(q, k, positions)
        q2, k2 = rope(q, k, translated)
        score1 = torch.einsum("blhd,bshd->bhls", q1, k1)
        score2 = torch.einsum("blhd,bshd->bhls", q2, k2)
        self.assertTrue(torch.allclose(score1, score2, atol=2e-5, rtol=2e-5))

    def test_rope_supports_subject_selected_batched_positions(self) -> None:
        torch.manual_seed(11)
        rope = MontageRoPE2D(head_dim=62)
        q = torch.randn(2, 3, 4, 62)
        k = torch.randn(2, 3, 4, 62)
        positions = torch.randn(2, 3, 2)
        translations = torch.tensor([[[3.0, -2.0]], [[-5.0, 7.0]]])
        q1, k1 = rope(q, k, positions)
        q2, k2 = rope(q, k, positions + translations)
        score1 = torch.einsum("blhd,bshd->bhls", q1, k1)
        score2 = torch.einsum("blhd,bshd->bhls", q2, k2)
        self.assertTrue(
            torch.allclose(score1, score2, atol=2e-5, rtol=2e-5)
        )

    def test_encoder_routes_each_sample_to_its_subject_montage(self) -> None:
        model = BrainViT(
            sequence_length=250,
            num_subjects=10,
            num_queries=16,
            transformer_layers=1,
        ).eval()
        encoder = model.encoder
        # Published rows are equal, so perturb a test-only copy to prove that
        # batch routing uses the requested row rather than always row zero.
        encoder.electrode_montage_xy[1, 0, 0] += 1.0
        electrode_ids = encoder._electrode_ids(63, torch.device("cpu"))
        positions = encoder._rotary_positions(
            electrode_ids,
            include_subject_token=False,
            montage_subject_ids=torch.tensor([0, 1]),
        )
        self.assertEqual(tuple(positions.shape), (2, 63, 2))
        self.assertNotEqual(positions[0, 0, 0], positions[1, 0, 0])

    def test_strict_loso_keeps_montage_but_disables_subject_token(self) -> None:
        model = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
        ).eval()
        model.set_subject_conditioning_enabled(False)
        # Row nine is valid montage metadata but would be out of range for the
        # one-row learned SubjectEmbedding.  A successful forward therefore
        # proves strict LOSO did not activate the learned subject token.
        with torch.no_grad():
            output = model(
                torch.randn(1, 63, 250),
                torch.tensor([9], dtype=torch.long),
            )
        self.assertEqual(tuple(output.shape), (1, 1024))

    def test_brainvit_supports_63_and_posterior_17_channels(self) -> None:
        torch.manual_seed(2)
        model = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="montage_rope_2d",
        ).to("cpu").eval()
        with torch.no_grad():
            output_63 = model(torch.randn(2, 63, 250), torch.zeros(2, dtype=torch.long))
            output_17 = model(torch.randn(2, 17, 250), torch.zeros(2, dtype=torch.long))
        self.assertEqual(tuple(output_63.shape), (2, 1024))
        self.assertEqual(tuple(output_17.shape), (2, 1024))
        self.assertIsNone(model.encoder.electrode_embedding)

    def test_additive_mode_keeps_absolute_id_and_enables_rope(self) -> None:
        torch.manual_seed(3)
        learned = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="learned_id",
        ).eval()
        torch.manual_seed(3)
        additive = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="learned_id_plus_montage_rope_2d",
        ).to("cpu").eval()
        self.assertIsNotNone(additive.encoder.electrode_embedding)
        self.assertIsNotNone(
            additive.encoder.encoder.attn_layers[0].attention.rotary_embedding
        )
        # RoPE buffers are non-persistent, so the additive ablation has exactly
        # the learned-ID parameter/state layout; only its Q/K computation differs.
        self.assertEqual(set(learned.state_dict()), set(additive.state_dict()))
        self.assertEqual(
            sum(parameter.numel() for parameter in learned.parameters()),
            sum(parameter.numel() for parameter in additive.parameters()),
        )

    def test_brainvit_default_is_additive_position_encoding(self) -> None:
        model = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
        )
        self.assertEqual(
            model.electrode_position_encoding,
            "learned_id_plus_montage_rope_2d",
        )
        self.assertIsNotNone(model.encoder.electrode_embedding)
        self.assertIsNotNone(
            model.encoder.encoder.attn_layers[0].attention.rotary_embedding
        )

    def test_reconstruction_last_layer_lora_preserves_rope_interface(self) -> None:
        torch.manual_seed(4)
        model = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
        ).eval()
        layer = model.encoder.encoder.attn_layers[-1]
        adapter = LastTransformerLayerLoRA(layer, rank=8).eval()
        tokens = torch.randn(2, 64, 250)
        electrode_ids = model.encoder._electrode_ids(63, tokens.device)
        positions = model.encoder._rotary_positions(
            electrode_ids, include_subject_token=True
        )
        with torch.no_grad():
            expected, _ = layer(
                tokens,
                attn_mask=None,
                tau=None,
                delta=None,
                rotary_positions=positions,
            )
            actual = adapter(tokens, rotary_positions=positions)
        # Every LoRA up-projection is zero initialized, so the task-only path
        # must reproduce the frozen montage-RoPE layer before training.
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_native_openclip_readout_bypasses_fused_retrieval_projection(
        self,
    ) -> None:
        torch.manual_seed(5)
        retrieval = BrainViTLatentMoE(
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
        ).eval()
        model = BrainViTTaskSpecificReconstruction(
            retrieval,
            openclip_lora_placement="last_transformer",
            openclip_readout_arch="context_native",
            openclip_context_queries=16,
            openclip_residual_rank=32,
            openclip_residual_depth=1,
        ).eval()
        self.assertIsInstance(
            model.openclip_adapter, OpenCLIPContextNativeAdapter
        )
        self.assertFalse(hasattr(model.openclip_adapter, "resampler"))
        self.assertFalse(hasattr(model.openclip_adapter, "projection"))
        retrieval_storage = {
            parameter.data_ptr() for parameter in retrieval.parameters()
        }
        adapter_storage = {
            parameter.data_ptr()
            for parameter in model.openclip_adapter.parameters()
        }
        self.assertTrue(retrieval_storage.isdisjoint(adapter_storage))

        eeg = torch.randn(1, 63, 250)
        # Within-subject reconstruction keeps the historical public IDs 1..10;
        # row selection is converted to zero-based montage indices internally.
        subject_ids = torch.ones(1, dtype=torch.long)
        with torch.no_grad():
            retrieval_before = model.forward_retrieval(eeg, subject_ids)[0]
            native_openclip = model.forward_openclip(eeg, subject_ids)
            model.openclip_adapter.native_projection.weight.add_(0.1)
            retrieval_after = model.forward_retrieval(eeg, subject_ids)[0]
        self.assertEqual(tuple(native_openclip.shape), (1, 1024))
        self.assertTrue(torch.equal(retrieval_before, retrieval_after))


if __name__ == "__main__":
    unittest.main()
