"""Tensors stored once per run come back exactly when a checkpoint is read."""
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import torch

from bha.checkpoint_io import SHARED_KEY, load_checkpoint, split_shared

SHARED = "retrieval/nsd/seed42/within/joint8/nsd_input_adapter.pt"


class SharedTensorsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        torch.manual_seed(0)
        self.adapter = {f"linears.{i}.{name}": torch.randn(4, 3 + i) if name == "weight" else torch.randn(4)
                        for i in range(2) for name in ("weight", "bias")}

    def tearDown(self):
        self._tmp.cleanup()

    def save(self, relative, payload):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        return path

    def assert_same(self, a, b):
        self.assertEqual(list(sorted(a)), list(sorted(b)))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_state_dict_round_trip(self):
        state = OrderedDict(logit_scale=torch.tensor(2.5))
        state.update({f"nsd_input_adapter.{k}": v for k, v in self.adapter.items()})
        state._metadata = OrderedDict({"": {"version": 1}})
        stripped, shared = split_shared(state, prefix="nsd_input_adapter.", path=SHARED)
        self.assertEqual(stripped._metadata, state._metadata)
        self.assertEqual(sorted(k for k in stripped if k != SHARED_KEY), ["logit_scale"])
        self.save(SHARED, shared)
        path = self.save("retrieval/nsd/seed42/within/joint8/stage1/models/best.pth", stripped)
        loaded = load_checkpoint(path, map_location="cpu", weights_only=False)
        self.assertIsInstance(loaded, OrderedDict)
        self.assertEqual(loaded._metadata, state._metadata)
        self.assert_same(loaded, state)

    def test_nested_payload_in_another_branch(self):
        model = {"heads.weight": torch.randn(2, 2)}
        model.update({f"brain.nsd_input_adapter.{k}": v for k, v in self.adapter.items()})
        payload = {"model": model, "config": {"seed": 42}}
        stripped, shared = split_shared(payload, prefix="brain.nsd_input_adapter.",
                                        container="model", path=SHARED)
        self.assertIn("brain.nsd_input_adapter.linears.0.weight", payload["model"])  # input untouched
        self.save(SHARED, shared)
        path = self.save("reconstruction/nsd/seed42/joint8/training/best.pt", stripped)
        loaded = load_checkpoint(path, map_location="cpu", weights_only=False)
        self.assertEqual(loaded["config"], {"seed": 42})
        self.assertNotIn(SHARED_KEY, loaded)
        self.assert_same(loaded["model"], model)

    def test_plain_checkpoint_is_unchanged(self):
        path = self.save("plain.pt", {"model": {"w": torch.ones(2)}, "epoch": 3})
        loaded = load_checkpoint(path, map_location="cpu", weights_only=False)
        self.assertEqual(loaded["epoch"], 3)
        self.assertTrue(torch.equal(loaded["model"]["w"], torch.ones(2)))
        tensor = self.save("features.pt", torch.arange(3))
        self.assertTrue(torch.equal(load_checkpoint(tensor), torch.arange(3)))

    def test_missing_shared_file_names_it(self):
        state = {f"nsd_input_adapter.{k}": v for k, v in self.adapter.items()}
        stripped, _ = split_shared(state, prefix="nsd_input_adapter.", path=SHARED)
        path = self.save("retrieval/nsd/seed42/within/joint8/stage1/models/best.pth", stripped)
        with self.assertRaises(FileNotFoundError) as caught:
            load_checkpoint(path, map_location="cpu")
        self.assertIn(SHARED, str(caught.exception))

    def test_truncated_shared_file_is_rejected(self):
        state = {f"nsd_input_adapter.{k}": v for k, v in self.adapter.items()}
        stripped, shared = split_shared(state, prefix="nsd_input_adapter.", path=SHARED)
        shared.pop("linears.1.bias")
        self.save(SHARED, shared)
        path = self.save("retrieval/nsd/seed42/within/joint8/stage1/models/best.pth", stripped)
        with self.assertRaises(RuntimeError):
            load_checkpoint(path, map_location="cpu")


if __name__ == "__main__":
    unittest.main()
