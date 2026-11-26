#!/usr/bin/env python3
"""Prepare TVSD (macaque multi-unit activity) in the THINGS-MEG on-disk layout.

Input (``--source``): one directory with

    images.csv        one row per image, ordered by ``image_index`` (0..22347) with the
                      columns ``image_index``, ``official_split`` (train/test),
                      ``concept_id``, ``image_id`` and ``source_image_path`` (the THINGS
                      image; absolute, or relative to ``--things-images``)
    monkeyN.h5, monkeyF.h5   per animal:
        profiles/official_reproduction/train/spatiotemporal        [22248, 1024, 5]
        profiles/official_reproduction/train/image_indices         [22248]
        profiles/official_reproduction/test_trials/spatiotemporal  [100, 30, 1024, 5]
        profiles/official_reproduction/test/image_indices          [100]
        profiles/official_reproduction/stats/spatiotemporal/{train_valid_channel_mask,
            train_mean, train_std}                                 per recording day
        raw_features/spatiotemporal                                [trials, 1024, 5]
        metadata/{ALLMAT, train_trial_rows, test_trial_rows, roi}

i.e. the normalized MUA of the dataset in 5 time bins (window centres 12.5 to
112.5 ms) with its per-day normalization statistics.  ``docs/datasets/tvsd.md``
describes how this container relates to the files of the dataset release.

Sub-commands:

    official   all 1854 training concepts (22,248 images, one presentation each,
               concept-major) and 100 test images x 30 presentations (image-major);
               sub-01 = monkey N, sub-02 = monkey F; valid channels only; a THINGS-style
               image tree whose sorted folder/file order equals the row order
    zeroshot   the 100 test concepts are removed from training (1754 concepts x 12 =
               21,048 presentations).  Normalization is refit without the removed
               concepts: per recording day, channel and bin, mean and std (ddof=1,
               NaN-aware) of the RETAINED training trials only; training and test
               trials are z-scored with these statistics.  Feature tables and the
               image tree are subset from the ``official`` ones.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from pathlib import Path

import numpy as np

PROFILE = "profiles/official_reproduction"
ANIMALS = (("sub-01", "monkeyN"), ("sub-02", "monkeyF"))
N_TRAIN, N_TEST, PER_CONCEPT = 22248, 100, 12
TIMES = np.array([0.0125, 0.0375, 0.0625, 0.0875, 0.1125])  # window centres (s)


def read_images(source: Path):
    with (source / "images.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["image_index"]) for r in rows] == list(range(len(rows)))
    train = [r for r in rows if r["official_split"] == "train"]
    test = [r for r in rows if r["official_split"] == "test"]
    assert len(train) == N_TRAIN and len(test) == N_TEST
    return train, test


def save_pickle(directory: Path, name: str, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / (name + ".tmp")
    with open(tmp, "wb") as handle:
        pickle.dump(payload, handle, protocol=4)
    tmp.replace(directory / name)


def channel_names(handle, mask) -> list[str]:
    roi = handle["metadata/roi"].asstr()[:][mask]
    return [f"{roi[i]}_{c:04d}" for i, c in enumerate(np.flatnonzero(mask))]


# --------------------------------------------------------------- official
def command_official(args: argparse.Namespace) -> None:
    import h5py

    train, test = read_images(args.source)
    out = args.out

    def tree(split_rows, name, per_folder):
        root = out / "images_set" / name
        root.mkdir(parents=True, exist_ok=True)
        concepts = []
        for i, r in enumerate(split_rows):
            if per_folder == 1 or i % per_folder == 0:
                concepts.append(r["concept_id"])
                assert per_folder == 1 or all(
                    x["concept_id"] == r["concept_id"] for x in split_rows[i:i + per_folder])
            d = root / f"{len(concepts):05d}_{concepts[-1]}"
            d.mkdir(exist_ok=True)
            link = d / f"{i % per_folder if per_folder > 1 else 0:02d}_{r['image_id']}"
            if not link.exists():
                image = Path(r["source_image_path"])
                if not image.is_absolute():
                    if args.things_images is None:
                        raise SystemExit("images.csv holds relative paths: give --things-images")
                    image = args.things_images / image
                link.symlink_to(image.resolve())
        return concepts

    c_train = tree(train, "training_images", PER_CONCEPT)
    c_test = tree(test, "test_images", 1)
    print("train concepts", len(c_train), "test concepts", len(c_test),
          "test concepts seen in train", len(set(c_test) & set(c_train)))

    for sub, monkey in ANIMALS:
        with h5py.File(args.source / f"{monkey}.h5", "r") as f:
            mask = f[f"{PROFILE}/stats/spatiotemporal/train_valid_channel_mask"][:].astype(bool)
            ti = f[f"{PROFILE}/train/image_indices"][:]
            si = f[f"{PROFILE}/test/image_indices"][:]
            assert (ti == np.arange(N_TRAIN)).all() and (si == np.arange(N_TRAIN, N_TRAIN + N_TEST)).all(), \
                "unexpected order"
            xtr = f[f"{PROFILE}/train/spatiotemporal"][:][:, mask]
            xte = f[f"{PROFILE}/test_trials/spatiotemporal"][:][:, :, mask]
            names = channel_names(f, mask)
        xtr = np.nan_to_num(xtr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        xte = np.nan_to_num(xte, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32).reshape(-1, xtr.shape[1], 5)
        for name, x in (("preprocessed_meg_training.pkl", xtr), ("preprocessed_meg_test.pkl", xte)):
            save_pickle(out / "data" / sub, name,
                        dict(meg_data=x, times=TIMES, ch_names=names, monkey=monkey))
        print(sub, monkey, "channels", int(mask.sum()), "train", xtr.shape, "test", xte.shape)


# --------------------------------------------------------------- zeroshot
def day_stats(raw, allmat, trial_rows, n_days):
    day = allmat[trial_rows, 5].astype(int) - 1      # 1-based recording-day column
    mean = np.full((n_days,) + raw.shape[1:], np.nan)
    std = np.full_like(mean, np.nan)
    for d in range(n_days):
        sel = trial_rows[day == d]
        if len(sel) < 2:
            continue
        x = raw[np.sort(sel)].astype(np.float64)
        mean[d] = np.nanmean(x, 0)
        std[d] = np.nanstd(x, 0, ddof=1)
    return mean, std


def command_zeroshot(args: argparse.Namespace) -> None:
    import h5py
    import torch

    n_keep, n_concepts_keep = 21048, 1754
    train, test = read_images(args.source)
    test_concepts = {r["concept_id"] for r in test}
    assert len(test_concepts) == 100
    keep = np.array([r["concept_id"] not in test_concepts for r in train])
    assert keep.sum() == n_keep, keep.sum()
    concepts_all = [train[i]["concept_id"] for i in range(0, N_TRAIN, PER_CONCEPT)]
    assert all(train[i]["concept_id"] == concepts_all[i // PER_CONCEPT] for i in range(N_TRAIN))
    keep_concepts = np.array([c not in test_concepts for c in concepts_all])
    assert keep_concepts.sum() == n_concepts_keep and (np.repeat(keep_concepts, PER_CONCEPT) == keep).all()
    audit = {"removed_concepts": sorted(test_concepts), "train_rows_kept": int(n_keep),
             "train_concepts_kept": n_concepts_keep}
    official, out = args.official, args.out

    # ---------------- neural data ----------------
    for sub, monkey in ANIMALS:
        with h5py.File(args.source / f"{monkey}.h5", "r") as f:
            st = f[f"{PROFILE}/stats/spatiotemporal"]
            mask = st["train_valid_channel_mask"][:].astype(bool)
            tr_mean, tr_std = st["train_mean"][:], st["train_std"][:]
            allmat = f["metadata/ALLMAT"][:]
            trr = f["metadata/train_trial_rows"][:]
            ter = f["metadata/test_trial_rows"][:]
            raw = f["raw_features/spatiotemporal"][:]
            names = channel_names(f, mask)
        n_days = tr_mean.shape[0]
        # 1) the recomputation reproduces the stored statistics on all training trials
        m_all, s_all = day_stats(raw, allmat, trr, n_days)
        ok = np.isfinite(tr_mean) & np.isfinite(m_all)
        e_mean = float(np.max(np.abs(m_all[ok] - tr_mean[ok])))
        ok2 = np.isfinite(tr_std) & np.isfinite(s_all)
        e_std = float(np.max(np.abs(s_all[ok2] - tr_std[ok2]) / np.maximum(tr_std[ok2], 1e-12)))
        assert e_mean < 1e-3 and e_std < 1e-3, (e_mean, e_std)
        # 2) refit on the retained trials
        m_zs, s_zs = day_stats(raw, allmat, trr[keep], n_days)
        te_days = np.unique(allmat[ter.reshape(-1), 5].astype(int) - 1)
        assert np.isfinite(m_zs[te_days][:, mask]).all() and (s_zs[te_days][:, mask] > 0).all(), \
            "test day without retained stats"

        def z(rows_, mean, std):
            d = allmat[rows_, 5].astype(int) - 1
            x = (raw[rows_].astype(np.float64) - mean[d]) / std[d]
            return np.nan_to_num(x[:, mask], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        xtr = z(trr[keep], m_zs, s_zs)
        xte = z(ter.reshape(-1), m_zs, s_zs)
        # change against the statistics of all training trials (audit only)
        d_tr = np.abs(xtr - z(trr[keep], tr_mean, tr_std))
        d_te = np.abs(xte - z(ter.reshape(-1), tr_mean, tr_std))
        for name, x in (("preprocessed_meg_training.pkl", xtr), ("preprocessed_meg_test.pkl", xte)):
            save_pickle(out / "data" / sub, name,
                        dict(meg_data=x, times=TIMES, ch_names=names, monkey=monkey,
                             normalization="train_statistics_per_day_zeroshot_retained_trials"))
        audit[sub] = dict(channels=int(mask.sum()), train=list(xtr.shape), test=list(xte.shape),
                          stat_check_max_abs_mean=e_mean, stat_check_max_rel_std=e_std,
                          mean_abs_change_vs_all_train_stats_train=float(d_tr.mean()),
                          mean_abs_change_vs_all_train_stats_test=float(d_te.mean()))
        print(sub, audit[sub], flush=True)

    # ---------------- features ----------------
    for src in sorted((official / "features").rglob("*_train.pt")):
        if "shards" in src.parts:
            continue
        rel = src.relative_to(official / "features")
        dst = out / "features" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        d = torch.load(src, map_location="cpu", weights_only=False)
        newd = {}
        for k, v in d.items():
            if torch.is_tensor(v) and v.shape[0] == N_TRAIN:
                newd[k] = v[torch.from_numpy(keep)].clone()
            elif torch.is_tensor(v) and v.shape[0] == 1854:
                newd[k] = v[torch.from_numpy(keep_concepts)].clone()
            elif isinstance(v, list) and len(v) == N_TRAIN:
                newd[k] = [x for x, kk in zip(v, keep) if kk]
            elif k == "metadata":
                newd[k] = dict(v, zero_shot_subset="TVSD train rows without the 100 test concepts (21048 of 22248)")
            else:
                raise RuntimeError(f"unhandled key {k} in {src}")
        torch.save(newd, dst)
        tst = src.with_name(src.name.replace("_train.pt", "_test.pt"))
        tdst = dst.with_name(tst.name)
        if tst.exists() and not tdst.exists():
            tdst.symlink_to(tst.resolve())
        print("feature", rel, flush=True)

    # ---------------- images ----------------
    src_tr = official / "images_set" / "training_images"
    dst_tr = out / "images_set" / "training_images"
    dst_tr.mkdir(parents=True, exist_ok=True)
    folders = sorted(d for d in os.listdir(src_tr) if (src_tr / d).is_dir())
    assert len(folders) == 1854 and [f.split("_", 1)[1] for f in folders] == concepts_all
    for f_, k in zip(folders, keep_concepts):
        if k and not (dst_tr / f_).exists():
            (dst_tr / f_).symlink_to((src_tr / f_).resolve())
    if not (out / "images_set" / "test_images").exists():
        (out / "images_set" / "test_images").symlink_to((official / "images_set" / "test_images").resolve())
    assert len(os.listdir(dst_tr)) == n_concepts_keep
    (out / "data" / "split_audit.json").write_text(json.dumps(audit, indent=1))
    print("TVSD_ZEROSHOT_BUILD_DONE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("official", help="Official split (1854 training concepts).")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="<tvsd root>/official")
    p.add_argument("--things-images", type=Path, default=None)
    p.set_defaults(run=command_official)
    p = commands.add_parser("zeroshot", help="Zero-shot split (test concepts removed from training).")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--official", type=Path, required=True,
                   help="Finished 'official' directory including its extracted features.")
    p.add_argument("--out", type=Path, required=True, help="<tvsd root>/zeroshot")
    p.set_defaults(run=command_zeroshot)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
