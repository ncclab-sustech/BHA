"""Natural Scenes Dataset (NSD, 7T fMRI) with the THINGS-MEG recipe.

Active with ``--dataset nsd`` (``bha.data.dataset_switch``);
otherwise nothing in this module is used and the THINGS code paths are unchanged.

What the switch changes (see ``docs/datasets/nsd.md``):

* Input tokenizer.  ``BrainViT`` gets a subject-specific linear input adapter
  (``NSDVoxelAdapter``): nsdgeneral voxels of subject s -> a [C_tok, T_tok]
  token grid (default 128 x 32 = 4096 values, the width of MindEye2's
  subject-specific ridge).  Everything after the adapter (channel Transformer,
  canonical-ATMS readout, fusion target, Stage-1/2 heads, gates) is shared by
  all subjects.  The adapter is the ONLY subject-specific module (the learned
  BrainViT subject token is disabled by the launcher).
* Data.  ``NSDDataset`` replaces ``MEGDataset``.  A brain row is the padded
  voxel vector of its subject plus one trailing column that stores the
  zero-based subject index, so the adapter can route every row (including
  signal-averaged rows; averaging is always subject-pure) without changing
  any call signature in the trainers.
* "Class" = one NSD image (conditions_per_class = 1).  Training rows are
  single trials; validation and test rows are repetition averages.

The adapter lives next to the dataset because it is defined by the staged
data (voxel counts per subject come from ``manifest.json``).

Environment:
  BHA_NSD_DATA=<dir>        staged data (manifest.json written by
                            ``bha.data.prepare_nsd split``); set automatically
                            from the entry point's data-root argument
  BHA_NSD_TOKENS=128        C_tok (BrainViT channel tokens)
  BHA_NSD_TOKEN_DIM=32      T_tok (BrainViT "time samples" per token)
  BHA_NSD_ABSORB_VAL=<subjects|all>
                            MindEye2 protocol, final fine-tuning: add the
                            validation images of these subjects to training;
                            set from the trainers' absorb-validation option
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from bha.data import dataset_switch

DEFAULT_TOKENS = 128
DEFAULT_TOKEN_DIM = 32


def is_nsd() -> bool:
    return dataset_switch.is_active("nsd")


def data_root() -> Path:
    value = os.environ.get("BHA_NSD_DATA", "").strip()
    if not value:
        raise RuntimeError("--dataset nsd requires BHA_NSD_DATA=<staged NSD data dir>")
    return Path(value)


@lru_cache(maxsize=None)
def manifest(root: str | None = None) -> dict:
    path = Path(root) if root else data_root()
    return json.loads((path / "manifest.json").read_text())


def absorb_validation(subjects: str | None) -> None:
    """Add the validation images of ``subjects`` ('all' or a comma list) to training.

    The trainers build ``NSDDataset`` in several places and in worker processes,
    so the choice travels in the process environment.
    """
    if subjects:
        os.environ["BHA_NSD_ABSORB_VAL"] = str(subjects)


def token_grid() -> tuple[int, int]:
    tokens = int(os.environ.get("BHA_NSD_TOKENS", DEFAULT_TOKENS))
    token_dim = int(os.environ.get("BHA_NSD_TOKEN_DIM", DEFAULT_TOKEN_DIM))
    if tokens <= 0 or token_dim <= 0:
        raise ValueError("BHA_NSD_TOKENS and BHA_NSD_TOKEN_DIM must be positive")
    return tokens, token_dim


def voxel_counts() -> list[int]:
    return [int(s["voxels"]) for s in manifest()["subjects"]]


def input_width() -> int:
    """Padded voxel width + 1 trailing subject-index column."""
    return max(voxel_counts()) + 1


def subject_index(name: str) -> int:
    """'sub-01' / 'subj01' / '1' -> zero-based index 0."""
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return int(digits) - 1


def subject_names() -> list[str]:
    return [f"sub-{int(s['subject']):02d}" for s in manifest()["subjects"]]


class NSDVoxelAdapter(nn.Module):
    """Subject-specific linear map voxels_s -> [C_tok, T_tok] (MindEye2-style ridge).

    Input rows are ``[B, Vmax + 1]``: voxels of subject s in the first V_s
    columns (zero padding after) and the zero-based subject index in the last
    column.  Each row is mapped by its own subject's ``nn.Linear(V_s, C*T)``.
    """

    def __init__(self, voxel_counts_: list[int], tokens: int, token_dim: int) -> None:
        super().__init__()
        self.voxel_counts = [int(v) for v in voxel_counts_]
        self.tokens = int(tokens)
        self.token_dim = int(token_dim)
        self.input_width = max(self.voxel_counts) + 1
        width = self.tokens * self.token_dim
        self.linears = nn.ModuleList([nn.Linear(v, width) for v in self.voxel_counts])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and tuple(x.shape[1:]) == (self.tokens, self.token_dim):
            return x
        if x.ndim == 3 and x.shape[1] == 1:
            x = x[:, 0]
        if x.ndim != 2 or x.shape[1] != self.input_width:
            raise ValueError(
                f"NSD adapter expects [B, {self.input_width}] rows (voxels + subject "
                f"column), got {tuple(x.shape)}"
            )
        subject = x[:, -1].round().long()
        if bool((subject < 0).any()) or bool((subject >= len(self.linears)).any()):
            raise ValueError("NSD subject column out of range")
        out = None
        for s in torch.unique(subject).tolist():
            rows = torch.nonzero(subject == s, as_tuple=True)[0]
            y = self.linears[s](x.index_select(0, rows)[:, : self.voxel_counts[s]])
            if out is None:
                out = y.new_zeros((x.shape[0], y.shape[1]))
            out = out.index_copy(0, rows, y.to(out.dtype))
        return out.view(x.shape[0], self.tokens, self.token_dim)


def build_adapter() -> NSDVoxelAdapter:
    tokens, token_dim = token_grid()
    return NSDVoxelAdapter(voxel_counts(), tokens, token_dim)


def _load_cls(path: str, key: str) -> torch.Tensor:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for k in (key, "cls_features", "embeddings", "features"):
            if k in raw:
                return raw[k].float()
        raise KeyError(f"no feature tensor in {path}")
    return raw.float()


class NSDDataset(Dataset):
    """Drop-in for MEGDataset (same __getitem__ tuple) on staged NSD data.

    train=True : rows = single trials of every training image of every
                 requested subject, followed by one repetition-averaged row per
                 validation image.  ``nsd_train_indices`` / ``nsd_val_indices``
                 give the two index sets.  labels index the union training
                 feature table (nsdId-sorted, shared1000 excluded).
    train=False: one repetition-averaged row per shared1000 image seen by the
                 (single) requested subject; labels index the shared1000 table.
    """

    conditions_per_class = 1
    trials_per_condition = 1

    def __init__(self, data_path=None, subjects=None, train=True, features_path=None,
                 extra_cls_features=None, return_subject_id=False, **_ignored):
        root = Path(data_path) if data_path else data_root()
        self.root = root
        self.manifest = manifest(str(root))
        self.train = bool(train)
        self.return_subject_id = bool(return_subject_id)
        all_names = [f"sub-{int(s['subject']):02d}" for s in self.manifest["subjects"]]
        self.subject_list = all_names
        self.subjects = list(subjects) if subjects else all_names
        self.loaded_subjects = self.subjects
        self.voxel_counts = [int(s["voxels"]) for s in self.manifest["subjects"]]
        self.width = max(self.voxel_counts) + 1
        split = "train" if self.train else "test"
        table = np.load(root / f"{split}_table_nsd.npy")
        self.table_nsd = table
        self.n_cls = int(table.shape[0])
        # image_root may be stored relative to the staged data directory.
        image_root = root / self.manifest["image_root"]
        self.img = [str(image_root / self.manifest["image_rel"][int(n)])
                    for n in table]
        self.text = [f"This picture is nsd{int(n):05d}" for n in table]
        self.ch_names = [f"nsd_voxel_input_{i}" for i in range(self.width)]
        self.times = torch.arange(self.width, dtype=torch.float32)
        self.n_imgs_per_class = 1
        self.samples_per_class = 1

        self._arrays: dict[tuple[int, str], np.ndarray] = {}
        kinds, subj, rows, labels = [], [], [], []
        self.nsd_train_indices: list[int] = []
        self.nsd_val_indices: list[int] = []
        val_block = []
        for name in self.subjects:
            s = subject_index(name)
            sdir = root / f"subj{s + 1:02d}"
            split_npz = np.load(sdir / "split.npz")
            if self.train:
                # recorded path (absolute, or relative to the staged data directory)
                trials_path = root / self.manifest["subjects"][s]["trials"]
                if not trials_path.is_file():
                    # relocated copy: <root>/../betas/subjXX/trials.npy
                    trials_path = root.parent / "betas" / f"subj{s + 1:02d}" / "trials.npy"
                self._arrays[(s, "trial")] = np.load(trials_path, mmap_mode="r")
                self._arrays[(s, "val")] = np.load(sdir / "val_avg.npy", mmap_mode="r")
                tr_rows = split_npz["train_rows"]
                tr_lab = split_npz["train_labels"]
                _absorb = os.environ.get("BHA_NSD_ABSORB_VAL", "").strip()
                if _absorb and (_absorb == "all" or name in _absorb.split(",")):
                    _nsd_ids = np.load(trials_path.parent / "trial_nsd_id.npy")
                    _extra = np.nonzero(np.isin(_nsd_ids, split_npz["val_nsd"]))[0]
                    _extra_lab = np.searchsorted(table, _nsd_ids[_extra])
                    if not np.array_equal(table[_extra_lab], _nsd_ids[_extra]):
                        raise RuntimeError("absorbed validation images missing from the train table")
                    tr_rows = np.concatenate([tr_rows, _extra])
                    tr_lab = np.concatenate([tr_lab, _extra_lab])
                    print(f"[NSD] {name}: validation images absorbed into training "
                          f"(+{len(_extra)} trials, {len(tr_rows)} total)", flush=True)
                start = len(kinds)
                kinds += ["trial"] * len(tr_rows)
                subj += [s] * len(tr_rows)
                rows += tr_rows.tolist()
                labels += tr_lab.tolist()
                self.nsd_train_indices += list(range(start, len(kinds)))
                val_lab = split_npz["val_labels"]
                val_block.append((s, val_lab))
            else:
                self._arrays[(s, "test")] = np.load(sdir / "test_avg.npy", mmap_mode="r")
                te_lab = split_npz["test_labels"]
                kinds += ["test"] * len(te_lab)
                subj += [s] * len(te_lab)
                rows += list(range(len(te_lab)))
                labels += te_lab.tolist()
        for s, val_lab in val_block:
            start = len(kinds)
            kinds += ["val"] * len(val_lab)
            subj += [s] * len(val_lab)
            rows += list(range(len(val_lab)))
            labels += val_lab.tolist()
            self.nsd_val_indices += list(range(start, len(kinds)))
        self._kinds = kinds
        self._rows = np.asarray(rows, dtype=np.int64)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.subject_ids = torch.as_tensor(subj, dtype=torch.long)
        self.data = None  # rows are materialised lazily (see __getitem__)

        features_path = Path(features_path) if features_path else None
        cache = torch.load(features_path / f"ViT-H-14_features_{split}.pt", weights_only=False)
        from bha.data.visual_cache import validate_openclip_cache
        validate_openclip_cache(cache, features_path / f"ViT-H-14_features_{split}.pt",
                                split=split, image_paths=self.img)
        self.img_features = cache["img_features"].float()
        self.text_features = cache["text_features"].float()
        if self.img_features.shape[0] != self.n_cls:
            raise RuntimeError("OpenCLIP table size differs from the NSD feature table")
        self.img_extra_cls = {}
        for name, cfg in (extra_cls_features or {}).items():
            path = cfg.get(f"{split}_path", "")
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"{name} features not found: {path}")
            feats = _load_cls(path, cfg.get("cls_key", "cls_features"))
            if feats.shape[0] != self.n_cls:
                raise RuntimeError(f"{name} table has {feats.shape[0]} rows, expected {self.n_cls}")
            self.img_extra_cls[name] = feats
        self.img_patch_features = None
        self.img_vae_features = None
        print(f"[NSD] split={split} subjects={self.subjects} rows={len(self._kinds)} "
              f"train_rows={len(self.nsd_train_indices)} val_rows={len(self.nsd_val_indices)} "
              f"table={self.n_cls} width={self.width}", flush=True)

    def __len__(self) -> int:
        return len(self._kinds)

    def row(self, index: int) -> torch.Tensor:
        s = int(self.subject_ids[index])
        array = self._arrays[(s, self._kinds[index])]
        x = torch.zeros(self.width, dtype=torch.float32)
        x[: self.voxel_counts[s]] = torch.from_numpy(np.array(array[self._rows[index]], dtype=np.float32))
        x[-1] = float(s)
        return x

    def __getitem__(self, index: int):
        x = self.row(index)
        label = self.labels[index]
        li = int(label)
        item = (x, label, self.text[li], self.text_features[li], self.img[li],
                self.img_features[li], li)
        if self.return_subject_id:
            return item + (self.subject_ids[index],)
        return item
