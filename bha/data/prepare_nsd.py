#!/usr/bin/env python3
"""Prepare the Natural Scenes Dataset (NSD) for the THINGS-MEG recipe.

Raw inputs (``--nsd-raw``, the directory layout of the public NSD release):

    nsddata_betas/ppdata/subjXX/func1pt8mm/betas_fithrf_GLMdenoise_RR/betas_sessionNN.nii.gz
    nsddata/ppdata/subjXX/func1pt8mm/roi/nsdgeneral.nii.gz
    nsddata/experiments/nsd/nsd_stim_info_merged.csv
    nsddata/stimuli/nsd/shared1000/*.png            (optional, image audit only)
    nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5    (optional, see ``images``)

Steps (each is a sub-command; see ``docs/datasets/nsd.md`` for the full chain):

    betas         trial-level nsdgeneral betas, z-scored per session over all trials
    renormalize   the same betas z-scored with training-trial statistics only
    images        the 73,000 stimuli as 425 x 425 PNGs, one folder per image
    split         train / validation / test split, averaged queries, manifest.json
    tables        teacher and VAE caches of all 73,000 images -> training-row order

``betas`` needs ``nibabel``; ``images`` needs Pillow (and ``h5py`` for the HDF5
option); ``tables`` needs PyTorch.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import csv
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

SESSIONS = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}
EVALUATED = (1, 2, 5, 7)
STIM_INFO = "nsddata/experiments/nsd/nsd_stim_info_merged.csv"
VISION = {"dinov2l": ("dinov2l/dinov2l_layer12_cls", 1024),
          "mae": ("mae/mae_layer18_cls", 1024),
          "dfn": ("dfn/dfn_layer6_cls", 768)}


def stim_rows(nsd_raw: Path) -> list[dict]:
    with (nsd_raw / STIM_INFO).open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["nsdId"]) for r in rows] == list(range(73000)), "unexpected nsd_stim_info order"
    return rows


# ------------------------------------------------------------------ betas
def _load_session(task):
    import nibabel as nib

    nsd_raw, subject, session, mask_path = task
    path = Path(nsd_raw) / (f"nsddata_betas/ppdata/subj{subject:02d}/func1pt8mm/"
                            f"betas_fithrf_GLMdenoise_RR/betas_session{session:02d}.nii.gz")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    image = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    del raw
    mask_img = nib.load(mask_path)
    mask = mask_img.get_fdata() > 0
    if image.shape != (*mask.shape, 750):
        raise RuntimeError(f"grid mismatch {image.shape} vs {mask.shape}")
    if not np.allclose(image.affine, mask_img.affine, atol=1e-4):
        raise RuntimeError("beta/mask affine mismatch")
    slope, inter = float(image.dataobj.slope), float(image.dataobj.inter)
    unscaled = image.dataobj.get_unscaled()
    selected = np.asarray(unscaled[mask], dtype=np.float64).T  # [750, V]
    del unscaled, image
    selected = selected * slope + inter
    return session, path.name, sha, selected


def command_betas(args: argparse.Namespace) -> None:
    """Trial-level betas in the MindEye/MindEye2 convention.

    ROI nsdgeneral (> 0, numpy C order); int16 * slope + inter, / 300 (percent
    signal change); per-voxel z-score within each session over its 750 trials
    (ddof=0; constant voxels -> 0).  Output per subject: ``trials.npy`` float32
    [n_trials, V] (session-major), ``trial_nsd_id.npy`` (0-based nsdId of every
    trial) and ``sessions.json``.
    """
    import nibabel as nib

    rows = stim_rows(args.nsd_raw)
    for subject in args.subjects:
        out = args.out / f"subj{subject:02d}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "COMPLETE").exists():
            print(f"subj{subject:02d} already complete", flush=True)
            continue
        n_sessions = SESSIONS[subject]
        n_trials = n_sessions * 750
        trial_nsd = np.full(n_trials, -1, dtype=np.int64)
        for row in rows:
            for rep in range(3):
                t = int(row[f"subject{subject}_rep{rep}"])
                if 0 < t <= n_trials:
                    if trial_nsd[t - 1] != -1:
                        raise RuntimeError("trial assigned twice")
                    trial_nsd[t - 1] = int(row["nsdId"])
        if (trial_nsd < 0).any():
            raise RuntimeError(f"subj{subject:02d}: {(trial_nsd < 0).sum()} trials without image")
        mask_path = args.nsd_raw / f"nsddata/ppdata/subj{subject:02d}/func1pt8mm/roi/nsdgeneral.nii.gz"
        n_vox = int((nib.load(mask_path).get_fdata() > 0).sum())
        trials = np.lib.format.open_memmap(out / "trials.partial.npy", mode="w+",
                                           dtype=np.float32, shape=(n_trials, n_vox))
        records = []
        tasks = [(str(args.nsd_raw), subject, s, str(mask_path)) for s in range(1, n_sessions + 1)]
        with cf.ProcessPoolExecutor(max_workers=min(args.workers, n_sessions)) as pool:
            for session, name, sha, selected in pool.map(_load_session, tasks):
                values = selected / 300.0  # percent signal change
                mean = values.mean(axis=0, keepdims=True)
                std = values.std(axis=0, keepdims=True)
                z = np.divide(values - mean, std, out=np.zeros_like(values), where=std > 0)
                if not np.isfinite(z).all():
                    raise RuntimeError(f"non-finite z in session {session}")
                trials[(session - 1) * 750: session * 750] = z.astype(np.float32)
                records.append({"session": session, "source": name, "sha256": sha,
                                "constant_voxels": int((std == 0).sum()),
                                "raw_mean_pct": float(values.mean()), "raw_std_pct": float(values.std())})
                print(f"subj{subject:02d} session{session:02d} done V={n_vox}", flush=True)
        trials.flush()
        del trials
        (out / "trials.partial.npy").replace(out / "trials.npy")
        np.save(out / "trial_nsd_id.npy", trial_nsd)
        records.sort(key=lambda r: r["session"])
        (out / "sessions.json").write_text(json.dumps({
            "subject": subject, "n_sessions": n_sessions, "n_trials": n_trials,
            "n_voxels": n_vox, "roi": "nsdgeneral (func1pt8mm)",
            "preprocessing": "betas_fithrf_GLMdenoise_RR func1pt8mm; nsdgeneral>0 C-order; "
                             "/300; per-voxel z-score within session (ddof=0)",
            "sessions": records}, indent=1) + "\n")
        (out / "COMPLETE").write_text("ok\n")
        print(f"subj{subject:02d} COMPLETE trials={n_trials} voxels={n_vox}", flush=True)


# ------------------------------------------------------------ renormalize
def command_renormalize(args: argparse.Namespace) -> None:
    """Re-normalise the betas with TRAINING statistics only (MindEye2 protocol).

    Per session and voxel: z' = (v - mean_train) / std_train with mean/std over
    that session's non-shared1000 trials only (ddof=0; constant -> 0); the
    shared1000 (test) trials are transformed with the same statistics.  Because
    z-scoring is affine, re-normalising the session z-scores gives exactly the
    same result as z-scoring the raw values with the training statistics.
    """
    shared = {int(r["nsdId"]) for r in stim_rows(args.nsd_raw) if r["shared1000"] == "True"}
    assert len(shared) == 1000
    for s in args.subjects:
        si, so = args.src / f"subj{s:02d}", args.dst / f"subj{s:02d}"
        so.mkdir(parents=True, exist_ok=True)
        if (so / "COMPLETE").exists():
            print(f"subj{s:02d} already complete", flush=True)
            continue
        z = np.load(si / "trials.npy", mmap_mode="r")
        nsd = np.load(si / "trial_nsd_id.npy")
        out = np.lib.format.open_memmap(so / "trials.partial.npy", mode="w+", dtype=np.float32, shape=z.shape)
        is_test = np.isin(nsd, list(shared))
        meta = json.loads((si / "sessions.json").read_text())
        recs = []
        for k in range(z.shape[0] // 750):
            blk = np.asarray(z[k * 750:(k + 1) * 750], dtype=np.float64)
            tr = ~is_test[k * 750:(k + 1) * 750]
            m = blk[tr].mean(0, keepdims=True)
            sd = blk[tr].std(0, keepdims=True)
            y = np.divide(blk - m, sd, out=np.zeros_like(blk), where=sd > 0)
            assert np.isfinite(y).all()
            out[k * 750:(k + 1) * 750] = y.astype(np.float32)
            recs.append({"session": k + 1, "train_trials": int(tr.sum()), "test_trials": int((~tr).sum()),
                         "test_mean": float(y[~tr].mean()) if (~tr).any() else None,
                         "test_std": float(y[~tr].std()) if (~tr).any() else None})
        out.flush()
        del out
        (so / "trials.partial.npy").replace(so / "trials.npy")
        shutil.copy2(si / "trial_nsd_id.npy", so / "trial_nsd_id.npy")
        meta["preprocessing"] = (meta["preprocessing"] + "; then re-normalised per session and voxel with the "
                                 "mean/std of that session's non-shared1000 trials only (training statistics); "
                                 "shared1000 trials use the same statistics")
        meta["trainstats_sessions"] = recs
        (so / "sessions.json").write_text(json.dumps(meta, indent=1) + "\n")
        (so / "COMPLETE").write_text("ok\n")
        print(f"subj{s:02d} done sessions={len(recs)} test trials={int(is_test.sum())}", flush=True)


# ----------------------------------------------------------------- images
def _folder_name(row) -> str:
    return f"nsd{int(row['nsdId']):05d}_coco{int(row['cocoId'])}"


def _build_image(task):
    from PIL import Image

    row, out, coco = task
    nsd_id = int(row["nsdId"])
    dst = Path(out) / "all" / _folder_name(row) / f"nsd{nsd_id:05d}.png"
    if dst.is_file():
        return nsd_id
    img = Image.open(Path(coco) / row["cocoSplit"] / f"{int(row['cocoId']):012d}.jpg").convert("RGB")
    w, h = img.size
    t, b, l, r = ast.literal_eval(row["cropBox"])
    box = (round(l * w), round(t * h), round(w - r * w), round(h - b * h))
    cropped = img.crop(box).resize((425, 425), Image.BICUBIC)
    # Pixel data only: embedded ICC profiles of the COCO JPEGs are ignored by the
    # decoders and can make the PNG unreadable for the feature extractors.
    clean = Image.fromarray(np.asarray(cropped))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.png")
    clean.save(tmp, compress_level=1)
    os.replace(tmp, dst)
    return nsd_id


def _psnr(task):
    from PIL import Image

    row, out, nsd_raw = task
    nsd_id = int(row["nsdId"])
    ours = np.asarray(Image.open(Path(out) / "all" / _folder_name(row) / f"nsd{nsd_id:05d}.png")).astype(np.float64)
    ref_path = next((Path(nsd_raw) / "nsddata/stimuli/nsd/shared1000").glob(f"shared*_nsd{nsd_id + 1:05d}.png"))
    ref = np.asarray(Image.open(ref_path).convert("RGB")).astype(np.float64)
    mse = ((ours - ref) ** 2).mean()
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))


def command_images(args: argparse.Namespace) -> None:
    """Write the 73,000 stimuli as 425 x 425 PNGs.

    Layout (one folder per image, so the extractors keep nsdId order and their
    "first image per folder" test rule):
        OUT/all/nsdNNNNN_cocoC/nsdNNNNN.png          73,000 images, nsdId order
        OUT/shared1000/nsdNNNNN_cocoC/nsdNNNNN.png   hard links, 1000 shared images
        OUT/image_audit.json

    Default source: the COCO originals (``--coco`` with train2017/ and val2017/),
    cropped by ``cropBox`` (top, bottom, left, right fractions, rounded pixels) and
    resized to 425 x 425 with PIL bicubic.  This is how the stimuli of the reported
    runs were produced.  ``--stimuli-hdf5`` writes the official ``imgBrick`` instead.
    """
    from multiprocessing import Pool
    from PIL import Image

    rows = stim_rows(args.nsd_raw)
    out = args.out
    if args.stimuli_hdf5:
        import h5py

        with h5py.File(args.stimuli_hdf5, "r") as handle:
            brick = handle["imgBrick"]
            assert brick.shape == (73000, 425, 425, 3), brick.shape
            for i, row in enumerate(rows):
                dst = out / "all" / _folder_name(row) / f"nsd{i:05d}.png"
                if not dst.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.asarray(brick[i])).save(dst, compress_level=1)
                if i % 5000 == 0:
                    print("written", i, flush=True)
        recipe = "official nsd_stimuli.hdf5 imgBrick"
    else:
        if args.coco is None:
            raise SystemExit("images: give --coco (COCO originals) or --stimuli-hdf5")
        with Pool(args.workers) as pool:
            tasks = ((row, str(out), str(args.coco)) for row in rows)
            for i, _ in enumerate(pool.imap(_build_image, tasks, chunksize=64)):
                if i % 5000 == 0:
                    print("built", i, flush=True)
        recipe = "crop COCO by cropBox (top,bottom,left,right fractions, rounded px) -> PIL bicubic 425x425"
    shared = [r for r in rows if r["shared1000"] == "True"]
    assert len(shared) == 1000
    for r in shared:
        src = out / "all" / _folder_name(r) / f"nsd{int(r['nsdId']):05d}.png"
        dst = out / "shared1000" / _folder_name(r) / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(src, dst)
    audit = {"images_all": 73000, "images_shared1000": 1000, "recipe": recipe}
    if (args.nsd_raw / "nsddata/stimuli/nsd/shared1000").is_dir():
        with Pool(args.workers) as pool:
            values = pool.map(_psnr, [(r, str(out), str(args.nsd_raw)) for r in shared])
        audit["psnr_vs_official_shared1000_png"] = {
            "mean": float(np.mean(values)), "min": float(np.min(values)),
            "p01": float(np.percentile(values, 1)), "median": float(np.median(values))}
    (out / "image_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


# ------------------------------------------------------------------ split
def command_split(args: argparse.Namespace) -> None:
    """Stage the 8-subject split (MindEye2 conventions).

    Split per subject (seed 42):
      test  = shared1000 images the subject saw (query = mean of all observed
              repetitions; S1/2/5/7 have all 3 for all 1000).  Excluded from
              training and validation for EVERY subject.
      val   = round(val_ratio * n) of the subject's non-shared images, uniformly at
              random (RandomState(seed + subject)); query = repetition mean.
      train = remaining non-shared images; every observed single trial is a row.
    Feature tables: train table = nsdId-sorted union of all subjects' non-shared
    observed images (train + val); test table = the 1000 shared images (sorted).
    Outputs: OUT/manifest.json, OUT/{train,test}_table_nsd.npy,
             OUT/subjXX/{split.npz, val_avg.npy, test_avg.npy}
    """
    rows = stim_rows(args.nsd_raw)
    shared = np.array(sorted(int(r["nsdId"]) for r in rows if r["shared1000"] == "True"))
    assert len(shared) == 1000
    shared_set = set(shared.tolist())
    image_rel = [f"nsd{int(r['nsdId']):05d}_coco{int(r['cocoId'])}/nsd{int(r['nsdId']):05d}.png" for r in rows]
    for rel in (image_rel[0], image_rel[-1], image_rel[int(shared[0])]):
        if not (args.image_root / rel).is_file():
            raise FileNotFoundError(args.image_root / rel)

    per = {}
    for s in range(1, 9):
        bdir = args.betas / f"subj{s:02d}"
        assert (bdir / "COMPLETE").exists(), bdir
        trial_nsd = np.load(bdir / "trial_nsd_id.npy")
        trials = np.load(bdir / "trials.npy", mmap_mode="r")
        assert trials.shape[0] == len(trial_nsd)
        observed = np.unique(trial_nsd)
        test_imgs = np.array(sorted(set(observed.tolist()) & shared_set))
        nonshared = np.array(sorted(set(observed.tolist()) - shared_set))
        rng = np.random.RandomState(args.seed + s)
        n_val = int(round(args.val_ratio * len(nonshared)))
        perm = rng.permutation(len(nonshared))
        val_imgs = np.sort(nonshared[perm[:n_val]])
        train_imgs = np.sort(nonshared[perm[n_val:]])
        per[s] = dict(trial_nsd=trial_nsd, trials=trials, test=test_imgs, val=val_imgs,
                      train=train_imgs, nonshared=nonshared,
                      sessions=json.loads((bdir / "sessions.json").read_text()))

    train_table = np.array(sorted(set().union(*[set(per[s]["nonshared"].tolist()) for s in per])))
    test_table = shared
    assert not (set(train_table.tolist()) & shared_set)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "train_table_nsd.npy", train_table)
    np.save(args.out / "test_table_nsd.npy", test_table)

    subjects, checks = [], {}
    all_train = {}
    for s, d in per.items():
        sdir = args.out / f"subj{s:02d}"
        sdir.mkdir(exist_ok=True)
        tn = d["trial_nsd"]
        train_set = set(d["train"].tolist())
        train_rows = np.array([t for t in range(len(tn)) if tn[t] in train_set], dtype=np.int64)
        train_labels = np.searchsorted(train_table, tn[train_rows])
        assert np.array_equal(train_table[train_labels], tn[train_rows])
        val_labels = np.searchsorted(train_table, d["val"])
        assert np.array_equal(train_table[val_labels], d["val"])
        test_labels = np.searchsorted(test_table, d["test"])
        assert np.array_equal(test_table[test_labels], d["test"])

        def average(images):
            out = np.zeros((len(images), d["trials"].shape[1]), dtype=np.float32)
            reps = np.zeros(len(images), dtype=np.int64)
            index = {int(n): i for i, n in enumerate(images)}
            for t, n in enumerate(tn):
                i = index.get(int(n))
                if i is not None:
                    out[i] += d["trials"][t]
                    reps[i] += 1
            assert (reps > 0).all()
            return out / reps[:, None], reps
        val_avg, val_reps = average(d["val"])
        test_avg, test_reps = average(d["test"])
        np.save(sdir / "val_avg.npy", val_avg)
        np.save(sdir / "test_avg.npy", test_avg)
        np.savez(sdir / "split.npz", train_rows=train_rows, train_labels=train_labels,
                 train_nsd=d["train"], val_labels=val_labels, val_nsd=d["val"], val_reps=val_reps,
                 test_labels=test_labels, test_nsd=d["test"], test_reps=test_reps)
        train_reps = np.bincount(np.searchsorted(d["train"], tn[train_rows]), minlength=len(d["train"]))
        all_train[s] = train_set
        checks[f"subj{s:02d}"] = {
            "no_shared1000_in_train": not (train_set & shared_set),
            "no_shared1000_in_val": not (set(d["val"].tolist()) & shared_set),
            "train_val_disjoint": not (train_set & set(d["val"].tolist())),
            "finite_val_test": bool(np.isfinite(val_avg).all() and np.isfinite(test_avg).all()),
        }
        subjects.append({
            "subject": s, "voxels": int(d["trials"].shape[1]),
            # relative to the staged data directory, so the tree can be moved
            "trials": os.path.relpath((args.betas / f"subj{s:02d}" / "trials.npy").resolve(),
                                      args.out.resolve()),
            "sessions": d["sessions"]["n_sessions"], "acquired_trials": int(len(tn)),
            "train_images": int(len(d["train"])), "train_trials": int(len(train_rows)),
            "train_images_by_reps": {str(k): int((train_reps == k).sum()) for k in (1, 2, 3)},
            "val_images": int(len(d["val"])),
            "val_images_by_reps": {str(k): int((val_reps == k).sum()) for k in (1, 2, 3)},
            "test_images": int(len(d["test"])),
            "test_images_by_reps": {str(k): int((test_reps == k).sum()) for k in (1, 2, 3)},
            "evaluated": s in EVALUATED,
        })
    names = sorted(all_train)
    overlap = {f"{a}-{b}": len(all_train[a] & all_train[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    manifest = {
        "protocol": "NSD, 8 subjects, MindEye2-style split",
        "betas": per[1]["sessions"]["preprocessing"],
        "training_samples": "single trials (trial-level betas, 40/40/32/30/40/32/40/30 sessions)",
        "val_ratio": args.val_ratio, "seed": args.seed,
        "val_query": "mean of all observed repetitions of a held-out training image",
        "test_query": "mean of all observed repetitions of a shared1000 image",
        "image_root": os.path.relpath(args.image_root.resolve(), args.out.resolve()),
        "image_rel": image_rel,
        "train_table_size": int(len(train_table)), "test_table_size": int(len(test_table)),
        "subjects": subjects, "checks": checks,
        "cross_subject_train_image_overlap": overlap,
        "totals": {"train_trials": int(sum(x["train_trials"] for x in subjects)),
                   "train_images": int(sum(x["train_images"] for x in subjects)),
                   "val_images": int(sum(x["val_images"] for x in subjects))},
    }
    assert all(all(v.values()) for v in checks.values()), checks
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    summary = {k: v for k, v in manifest.items() if k != "image_rel"}
    (args.out / "manifest_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


# ----------------------------------------------------------------- tables
def _nsd_id(path) -> int:
    return int(Path(path).parts[-2].split("_")[0][3:])


def command_tables(args: argparse.Namespace) -> None:
    """Slice the 73,000-image caches into the tables read by the trainers.

    RAW (written by ``bha.data.features.extract_targets``; "train" = all 73,000
    stimuli in nsdId order, "test" = the 1000 shared images):
        OpenCLIP/ViT-H-14/ViT-H-14_features_{train,test}.pt
        vision_cls/{dinov2l,mae,dfn}/..._{train,test}.pt
        sdxl_vae_z_res512/sdxl_vae_latents_train.pt          (reconstruction only)
    OUT (same file names):
        train = rows of DATA/train_table_nsd.npy (69,566 non-shared images)
        test  = the 1000 shared images, nsdId order
        feature_audit.json, sdxl_vae_z_res512/vae_audit.json
    """
    import torch
    import torch.nn.functional as F

    train_table = torch.as_tensor(np.load(args.data / "train_table_nsd.npy"))
    test_table = np.load(args.data / "test_table_nsd.npy")
    audit = {"train_rows": int(train_table.numel()), "test_rows": int(len(test_table)), "teachers": {}}

    oc_dir = args.raw / "OpenCLIP/ViT-H-14"
    tr = torch.load(oc_dir / "ViT-H-14_features_train.pt", weights_only=False)
    te = torch.load(oc_dir / "ViT-H-14_features_test.pt", weights_only=False)
    assert [_nsd_id(x) for x in tr["image_paths"]] == list(range(73000)), "OpenCLIP 73k order"
    assert [_nsd_id(x) for x in te["image_paths"]] == test_table.tolist(), "OpenCLIP test order"
    idx = train_table.long()
    out_dir = args.out / "OpenCLIP/ViT-H-14"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(tr["metadata"])
    torch.save({"img_features": tr["img_features"][idx].contiguous(),
                "text_features": tr["text_features"][idx].contiguous(),
                "image_paths": [tr["image_paths"][i] for i in idx.tolist()],
                "metadata": dict(meta, split="train", nsd_table="train_table_nsd.npy")},
               out_dir / "ViT-H-14_features_train.pt")
    torch.save({"img_features": te["img_features"].contiguous(), "text_features": te["text_features"].contiguous(),
                "image_paths": list(te["image_paths"]),
                "metadata": dict(te["metadata"], split="test", nsd_table="test_table_nsd.npy")},
               out_dir / "ViT-H-14_features_test.pt")
    cons = F.cosine_similarity(te["img_features"].float(), tr["img_features"][torch.as_tensor(test_table)].float(), dim=-1)
    audit["teachers"]["openclip"] = {
        "train_shape": list(tr["img_features"][idx].shape), "test_shape": list(te["img_features"].shape),
        "finite": bool(torch.isfinite(tr["img_features"]).all() and torch.isfinite(te["img_features"]).all()),
        "mean_norm_train": float(tr["img_features"][idx].norm(dim=-1).mean()),
        "test_vs_73k_rows_cosine_min": float(cons.min()), "test_vs_73k_rows_cosine_mean": float(cons.mean()),
        "checkpoint": Path(str(meta.get("checkpoint"))).name, "preprocess": meta.get("preprocess")}

    for name, (stem, dim) in VISION.items():
        raw = torch.load(args.raw / "vision_cls" / f"{stem}_train.pt", weights_only=False)
        full, meta_v = raw["cls_features"], dict(raw["metadata"])
        test = torch.load(args.raw / "vision_cls" / f"{stem}_test.pt", weights_only=False)
        assert full.shape == (73000, dim), (name, full.shape)
        assert test["cls_features"].shape == (1000, dim)
        dst = args.out / "vision_cls" / f"{stem}_train.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cls_features": full[idx].contiguous(),
                    "metadata": dict(meta_v, split="train", image_count=int(idx.numel()), nsd_table="train_table_nsd.npy")}, dst)
        torch.save({"cls_features": test["cls_features"].contiguous(),
                    "metadata": dict(test["metadata"], split="test", nsd_table="test_table_nsd.npy")},
                   args.out / "vision_cls" / f"{stem}_test.pt")
        cons = F.cosine_similarity(test["cls_features"].float(), full[torch.as_tensor(test_table)].float(), dim=-1)
        audit["teachers"][name] = {
            "train_shape": list(full[idx].shape), "test_shape": list(test["cls_features"].shape),
            "finite": bool(torch.isfinite(full).all() and torch.isfinite(test["cls_features"]).all()),
            "mean_norm_train": float(full[idx].norm(dim=-1).mean()),
            "test_vs_73k_rows_cosine_min": float(cons.min()), "test_vs_73k_rows_cosine_mean": float(cons.mean()),
            "layer": meta_v.get("layer")}
    assert all(t["finite"] for t in audit["teachers"].values())
    (args.out / "feature_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))

    vae_raw = args.raw / "sdxl_vae_z_res512/sdxl_vae_latents_train.pt"
    if not vae_raw.is_file():
        print("no VAE cache found; reconstruction targets skipped")
        return
    raw = torch.load(vae_raw, map_location="cpu", weights_only=False)
    feats = raw["img_vae_features"]
    assert feats.shape == (73000, 16384), feats.shape
    assert [_nsd_id(x) for x in raw["image_paths"]] == list(range(73000)), "73k nsdId order"
    assert bool(torch.isfinite(feats).all())
    vae_out = args.out / "sdxl_vae_z_res512"
    vae_out.mkdir(parents=True, exist_ok=True)
    vae_audit = {}
    for split, table in (("train", np.asarray(train_table)), ("test", test_table)):
        rows = torch.as_tensor(table).long()
        oc = torch.load(out_dir / f"ViT-H-14_features_{split}.pt", map_location="cpu", weights_only=False)
        assert [_nsd_id(x) for x in oc["image_paths"]] == table.tolist(), \
            f"{split}: OpenCLIP table order differs from {split}_table_nsd.npy"
        value = feats[rows].contiguous()
        torch.save({"img_vae_features": value, "image_paths": [raw["image_paths"][i] for i in rows.tolist()],
                    "metadata": dict(raw["metadata"], split=split, nsd_table=f"{split}_table_nsd.npy",
                                     source="sdxl_vae_z_res512 cache of all 73,000 images (nsdId order)")},
                   vae_out / f"sdxl_vae_latents_{split}.pt")
        vae_audit[split] = {"shape": list(value.shape), "finite": bool(torch.isfinite(value).all()),
                            "mean": float(value.mean()), "std": float(value.std()),
                            "mean_l2_norm": float(value.norm(dim=-1).mean()),
                            "rows_match_openclip_table": True}
    (vae_out / "vae_audit.json").write_text(json.dumps(vae_audit, indent=2) + "\n")
    print(json.dumps(vae_audit, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("betas", help=command_betas.__doc__.split("\n")[0])
    p.add_argument("--nsd-raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(run=command_betas)

    p = commands.add_parser("renormalize", help=command_renormalize.__doc__.split("\n")[0])
    p.add_argument("--nsd-raw", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True, help="Output of 'betas'.")
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    p.set_defaults(run=command_renormalize)

    p = commands.add_parser("images", help=command_images.__doc__.split("\n")[0])
    p.add_argument("--nsd-raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--coco", type=Path, default=None, help="COCO root with train2017/ and val2017/.")
    p.add_argument("--stimuli-hdf5", type=Path, default=None, help="Official nsd_stimuli.hdf5.")
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(run=command_images)

    p = commands.add_parser("split", help=command_split.__doc__.split("\n")[0])
    p.add_argument("--nsd-raw", type=Path, required=True)
    p.add_argument("--betas", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True, help="<images>/all")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(run=command_split)

    p = commands.add_parser("tables", help=command_tables.__doc__.split("\n")[0])
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=command_tables)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
