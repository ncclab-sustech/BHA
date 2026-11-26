"""Exactness of the TVSD memory reductions (bha.models.encoders.tvsd_memory).

B: the sensor-row-chunked temporal stage (custom autograd Function with an
   analytic BatchNorm backward) must give the same loss, gradients, BatchNorm
   buffers and eval-mode outputs as the unchunked canonical-ATMS readout.
D: the batch-chunked forward of a frozen eval-mode brain must equal the
   unchunked forward.

Synthetic inputs; the reference is the same model run with the dataset switch
off.  Differences are bounded by fp32 summation order (the chunked path
accumulates the BatchNorm statistics in float64).
"""
import copy
import os
import unittest

import torch
import torch.nn.functional as F

from bha.data import dataset_switch
from bha.models.encoders.encoder_factory import build_encoder
from bha.models.encoders.tvsd_memory import chunked_frozen_forward

CHANNELS, TIME, BATCH = 64, 5, 32


def build_model(device):
    torch.manual_seed(42)
    return build_encoder(
        'brainvit', num_channels=CHANNELS, eeg_time_window=[0, TIME], num_latents=1024,
        num_queries=16, readout_type='sensor_atms_canonical',
        electrode_position_encoding='learned_id', temporal_position_encoding='dct_init',
        transformer_layers=1, model_dim=250, ff_dim=None, transformer_heads=4,
        train_visual_probability=0.0).to(device)


class TVSDMemoryTest(unittest.TestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in (
            dataset_switch.ENV_NAME, 'BHA_TVSD_CHUNK_GB', 'BHA_TVSD_BRAIN_CHUNK')}
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cuda':
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(BATCH, CHANNELS, TIME, generator=generator).to(self.device)
        self.targets = torch.randn(BATCH, 1024, generator=generator).to(self.device)
        self.subject_ids = torch.zeros(BATCH, dtype=torch.long, device=self.device)

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def _step(self, model, tvsd):
        dataset_switch.apply_dataset('tvsd' if tvsd else 'things-meg')
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        torch.manual_seed(123)   # identical dropout masks
        out = model(self.x, self.subject_ids)
        logits = F.normalize(out, dim=-1) @ F.normalize(self.targets, dim=-1).T * 14.3
        labels = torch.arange(BATCH, device=self.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        optimizer.zero_grad()
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        optimizer.step()
        return loss.item(), grads

    def test_chunked_temporal_stage_matches_unchunked_training_step(self):
        reference = build_model(self.device)
        chunked = copy.deepcopy(reference)
        os.environ['BHA_TVSD_CHUNK_GB'] = '0.0005'   # force many sensor-row chunks
        loss_ref, grads_ref = self._step(reference, tvsd=False)
        loss_new, grads_new = self._step(chunked, tvsd=True)
        self.assertAlmostEqual(loss_ref, loss_new, delta=1e-5 * max(1.0, abs(loss_ref)))
        self.assertEqual(grads_ref.keys(), grads_new.keys())
        scale = max(g.abs().max().item() for g in grads_ref.values())
        worst = max((grads_ref[k] - grads_new[k]).abs().max().item() for k in grads_ref)
        self.assertLess(worst, 1e-4 * scale + 1e-7)
        buffers_ref, buffers_new = dict(reference.named_buffers()), dict(chunked.named_buffers())
        for name, value in buffers_ref.items():
            if 'num_batches_tracked' in name:
                self.assertEqual(int(value), int(buffers_new[name]))
            elif 'running' in name:
                torch.testing.assert_close(buffers_new[name], value, rtol=1e-4, atol=1e-6)
        # eval mode (running statistics) after the step
        reference.eval()
        chunked.eval()
        with torch.no_grad():
            dataset_switch.apply_dataset('things-meg')
            out_ref = reference(self.x, self.subject_ids)
            dataset_switch.apply_dataset('tvsd')
            out_new = chunked(self.x, self.subject_ids)
        torch.testing.assert_close(out_new, out_ref, rtol=1e-2, atol=1e-3)

    def test_chunked_eval_stage_with_gradients_matches(self):
        """Reconstruction path: frozen eval-mode readout with autograd on."""
        model = build_model(self.device).eval()
        os.environ['BHA_TVSD_CHUNK_GB'] = '0.0005'
        results = {}
        for name in ('things-meg', 'tvsd'):
            dataset_switch.apply_dataset(name)
            x = self.x.clone().requires_grad_(True)
            out = model(x, self.subject_ids)
            (grad,) = torch.autograd.grad(out.square().mean(), x)
            results[name] = (out.detach(), grad)
        torch.testing.assert_close(results['tvsd'][0], results['things-meg'][0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(results['tvsd'][1], results['things-meg'][1], rtol=1e-3, atol=1e-7)

    def test_chunked_frozen_forward_matches_unchunked(self):
        frozen = build_model(self.device).eval().requires_grad_(False)
        dataset_switch.apply_dataset('tvsd')
        os.environ['BHA_TVSD_BRAIN_CHUNK'] = '8'
        with torch.no_grad():
            full = frozen(self.x, self.subject_ids, montage_subject_ids=None)
            pieces = chunked_frozen_forward(frozen, frozen, self.x, self.subject_ids,
                                            montage_subject_ids=None)
        self.assertEqual(full.shape, pieces.shape)
        # Small chunks may select other convolution kernels than the full batch, so
        # single elements differ at float32 rounding level (about 1e-6 absolute).
        torch.testing.assert_close(pieces, full, rtol=1e-4, atol=1e-5)

    def test_frozen_forward_falls_through_for_trainable_module(self):
        model = build_model(self.device).eval()   # parameters still require grad
        os.environ['BHA_TVSD_BRAIN_CHUNK'] = '8'
        calls = []

        def forward(eeg, subject_ids, **kwargs):
            calls.append(eeg.shape[0])
            return model(eeg, subject_ids, **kwargs)

        with torch.no_grad():
            chunked_frozen_forward(model, forward, self.x, self.subject_ids,
                                   montage_subject_ids=None)
        self.assertEqual(calls, [BATCH])


if __name__ == '__main__':
    unittest.main()
