"""Tests for full-wave BrainViT absolute-time basis ablations."""

from __future__ import annotations

import unittest

import torch

from bha.models.encoders.brain_vit import BrainViT


class BrainViTTemporalPositionTest(unittest.TestCase):
    def _model(self, mode: str) -> BrainViT:
        return BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="learned_id",
            temporal_position_encoding=mode,
        ).eval()

    def test_default_uses_learnable_dct_initialisation(self) -> None:
        torch.manual_seed(19)
        implicit = BrainViT(
            sequence_length=250,
            num_subjects=1,
            num_queries=16,
            transformer_layers=1,
            electrode_position_encoding="learned_id",
        )
        torch.manual_seed(19)
        explicit = self._model("dct_init")
        self.assertEqual(set(implicit.state_dict()), set(explicit.state_dict()))
        for name, value in implicit.state_dict().items():
            self.assertTrue(torch.equal(value, explicit.state_dict()[name]), name)

    def test_project_default_is_canonical_atms(self) -> None:
        model = BrainViT(num_subjects=1)
        self.assertEqual(model.readout_type, "sensor_atms_canonical")
        self.assertEqual(model.temporal_position_encoding, "dct_init")
        self.assertEqual(
            model.electrode_position_encoding,
            "learned_id_plus_montage_rope_2d",
        )
        self.assertEqual(model.transformer_layers, 1)
        self.assertIsInstance(model.enc_eeg, torch.nn.Identity)
        self.assertIsInstance(model.proj_eeg, torch.nn.Identity)

    def test_historical_random_initialisation_remains_explicit(self) -> None:
        model = self._model("learned_linear")
        expected = torch.eye(250) / 3.0
        weight = model.encoder.value_embedding.weight.detach()
        self.assertFalse(torch.allclose(weight @ weight.T, expected, atol=2e-5))

    def test_dct_basis_is_orthogonal_and_variance_matched(self) -> None:
        model = self._model("dct_init")
        weight = model.encoder.value_embedding.weight.detach()
        gram = weight @ weight.T
        expected = torch.eye(250) / 3.0
        self.assertTrue(torch.allclose(gram, expected, atol=2e-5, rtol=2e-5))
        self.assertTrue(model.encoder.value_embedding.weight.requires_grad)

    def test_fixed_modes_freeze_only_temporal_weight(self) -> None:
        for mode in ("fixed_sincos", "fixed_dct"):
            model = self._model(mode)
            self.assertFalse(model.encoder.value_embedding.weight.requires_grad)
            self.assertTrue(model.encoder.value_embedding.bias.requires_grad)
            self.assertTrue(model.encoder.electrode_embedding.requires_grad)

    def test_every_mode_runs_full_wave_forward(self) -> None:
        eeg = torch.randn(2, 63, 250)
        subject_ids = torch.zeros(2, dtype=torch.long)
        for mode in sorted(
            BrainViT(
                num_subjects=1,
                electrode_position_encoding="learned_id",
            ).encoder.TEMPORAL_POSITION_ENCODINGS
        ):
            with torch.no_grad():
                output = self._model(mode)(eeg, subject_ids)
            self.assertEqual(tuple(output.shape), (2, 1024), mode)
            self.assertTrue(torch.isfinite(output).all(), mode)


if __name__ == "__main__":
    unittest.main()
