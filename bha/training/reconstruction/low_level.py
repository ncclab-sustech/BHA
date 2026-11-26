"""
Low-level EEG → VAE latent regression training.

Two-phase pipeline:
  Phase 1: Train EEG encoder with MSE loss against SDXL VAE latent targets.
           Optional image-space losses via frozen VAE decoder:
             - Pixel reconstruction loss (L1 in decoded image space)
             - LPIPS perceptual loss (VGG backbone)
  Phase 2: Train a Schrödinger Bridge prior in normalised space to refine
           the encoder's predictions into higher-quality VAE latents.

Key differences from CLIP-space training (train.py):
  - Target is raw SDXL VAE latent (not L2-normalised CLIP CLS)
  - Loss is MSE regression (+ optional cosine/recon/LPIPS), not contrastive
  - Prior operates on normalised embeddings, denormalises at inference
"""

import os
import sys
import argparse
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from bha.data.things_eeg2 import EEGDataset
from bha.models.encoders.encoder_factory import build_encoder
from bha.models.priors import build_prior
from bha.models.priors.network import EmbeddingDataset

VISUAL_CHANNEL_INDICES = list(range(46, 63))
NUM_VISUAL_CHANNELS = len(VISUAL_CHANNEL_INDICES)


def load_vae_features(vae_path):
    """Load pre-extracted SDXL VAE latent features from .pt file."""
    data = torch.load(vae_path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        feats = data.get("img_vae_features", data.get("vae_latents", None))
    else:
        feats = data
    if feats is not None and feats.ndim > 2:
        feats = feats.flatten(1)
    return feats


def _decode_chunked(vae, latents, chunk_size=64):
    """Decode latents through a frozen VAE decoder in memory-safe chunks.

    Gradients flow through the decoder to the latent inputs; decoder
    parameters themselves stay frozen (requires_grad=False).
    """
    if latents.shape[0] <= chunk_size:
        return vae.decode(latents).sample
    chunks = []
    for i in range(0, latents.shape[0], chunk_size):
        chunks.append(vae.decode(latents[i:i + chunk_size]).sample)
    return torch.cat(chunks, dim=0)


def train_encoder_epoch(eeg_model, dataloader, optimizer, device,
                        vae_targets_all, channel_indices, cosine_weight=0.0,
                        vae=None, lpips_fn=None,
                        recon_weight=0.0, lpips_weight=0.0,
                        latent_shape=None, grad_accum_steps=1):
    """Train encoder for one epoch.

    Loss = MSE(latent)
         + cosine_weight * (1 - cos_sim)
         + recon_weight  * L1(decode(pred), decode(gt))   [frozen VAE decoder]
         + lpips_weight  * LPIPS(decode(pred), decode(gt)) [frozen VGG]

    Supports gradient accumulation: when grad_accum_steps > 1 the loss from
    each micro-batch is scaled by 1/grad_accum_steps and the optimizer only
    steps every grad_accum_steps micro-batches.
    """
    eeg_model.train()
    total_loss = 0.0
    n_batches = 0
    use_image_losses = (recon_weight > 0 or lpips_weight > 0) and vae is not None
    optimizer.zero_grad()

    for batch_idx, batch in enumerate(dataloader):
        eeg_data, labels = batch[0].float().to(device), batch[1]
        img_indices = batch[6] if len(batch) >= 7 else labels

        if channel_indices is not None:
            eeg_data = eeg_data[:, channel_indices, :]

        subject_ids = torch.zeros(eeg_data.size(0), dtype=torch.long, device=device)
        eeg_feats = eeg_model(eeg_data, subject_ids).float()

        vae_target = vae_targets_all[img_indices].to(device).float()

        loss = F.mse_loss(eeg_feats, vae_target)
        if cosine_weight > 0:
            cos_loss = 1.0 - F.cosine_similarity(eeg_feats, vae_target, dim=-1).mean()
            loss = loss + cosine_weight * cos_loss

        if use_image_losses:
            B = eeg_feats.shape[0]
            pred_2d = eeg_feats.view(B, *latent_shape)
            with torch.no_grad():
                gt_2d = vae_target.view(B, *latent_shape)
                gt_decoded = _decode_chunked(vae, gt_2d).clamp(-1, 1)
            pred_decoded = _decode_chunked(vae, pred_2d).clamp(-1, 1)

            if recon_weight > 0:
                loss = loss + recon_weight * F.l1_loss(pred_decoded, gt_decoded)
            if lpips_weight > 0 and lpips_fn is not None:
                loss = loss + lpips_weight * lpips_fn(pred_decoded, gt_decoded).mean()

        scaled_loss = loss / grad_accum_steps
        scaled_loss.backward()

        if (batch_idx + 1) % grad_accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()
        n_batches += 1

    # Handle remaining accumulated gradients at epoch end
    if n_batches % grad_accum_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_encoder(eeg_model, dataloader, device, vae_targets_all, channel_indices):
    """Evaluate encoder: return MSE and cosine similarity."""
    eeg_model.eval()
    all_eeg, all_vae = [], []

    for batch in dataloader:
        eeg_data, labels = batch[0].float().to(device), batch[1]
        img_indices = batch[6] if len(batch) >= 7 else labels

        if channel_indices is not None:
            eeg_data = eeg_data[:, channel_indices, :]

        subject_ids = torch.zeros(eeg_data.size(0), dtype=torch.long, device=device)
        eeg_feats = eeg_model(eeg_data, subject_ids).float()

        all_eeg.append(eeg_feats.cpu())
        all_vae.append(vae_targets_all[img_indices])

    all_eeg = torch.cat(all_eeg)
    all_vae = torch.cat(all_vae)

    mse = F.mse_loss(all_eeg, all_vae).item()
    cos = F.cosine_similarity(all_eeg, all_vae, dim=-1).mean().item()
    return mse, cos


@torch.no_grad()
def extract_features_ordered(eeg_model, dataloader, device, channel_indices,
                              vae_targets_all):
    """Extract encoder features and matching VAE targets in dataset order."""
    eeg_model.eval()
    eeg_list, vae_list = [], []

    for batch in dataloader:
        eeg_data, labels = batch[0].float().to(device), batch[1]
        img_indices = batch[6] if len(batch) >= 7 else labels

        if channel_indices is not None:
            eeg_data = eeg_data[:, channel_indices, :]

        subject_ids = torch.zeros(eeg_data.size(0), dtype=torch.long, device=device)
        eeg_feats = eeg_model(eeg_data, subject_ids)
        eeg_list.append(eeg_feats.cpu())
        vae_list.append(vae_targets_all[img_indices])

    return torch.cat(eeg_list), torch.cat(vae_list)


def save_prior_checkpoint(pipe, path):
    """Save bridge prior checkpoint with normalisation stats and EMA."""
    ckpt = {"state_dict": pipe.diffusion_prior.state_dict()}
    norm = pipe.get_normalization()
    ckpt.update({
        "mean_x0": norm["mean_x0"].cpu() if norm["mean_x0"] is not None else None,
        "std_x0":  norm["std_x0"].cpu()  if norm["std_x0"]  is not None else None,
        "mean_x1": norm["mean_x1"].cpu() if norm["mean_x1"] is not None else None,
        "std_x1":  norm["std_x1"].cpu()  if norm["std_x1"]  is not None else None,
    })
    if pipe._ema is not None:
        ckpt["ema_state"] = pipe._ema.state_dict()
    torch.save(ckpt, path)


def load_prior_checkpoint(pipe, path, device):
    """Load bridge prior checkpoint, restoring normalisation and EMA."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        pipe.diffusion_prior.load_state_dict(ckpt["state_dict"])
        if ckpt.get("mean_x0") is not None:
            pipe.set_normalization(
                ckpt["mean_x0"], ckpt["std_x0"],
                ckpt["mean_x1"], ckpt["std_x1"],
            )
        if ckpt.get("ema_state") is not None and pipe._ema is not None:
            pipe._ema.load_state_dict(ckpt["ema_state"], device=device)
    else:
        pipe.diffusion_prior.load_state_dict(ckpt)


def main():
    parser = argparse.ArgumentParser(
        description="Low-level EEG → VAE latent regression training")

    # Data paths
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--vae_features_dir", type=str, required=True,
                        help="Dir containing sdxl_vae_latents_{train,test}.pt")
    parser.add_argument("--output_dir", type=str, default="./outputs/lowlevel")
    parser.add_argument("--run_tag", type=str, default="",
                        help="Optional tag appended to the output directory path "
                             "(e.g. 'bs128' for batch-size sweep isolation)")
    parser.add_argument("--subject", type=str, default="sub-08")

    # Encoder
    parser.add_argument("--model_arch", type=str, default="atms_v2",
                        choices=["atms", "atms_v2", "shallownet", "deepnet",
                                 "eegnet", "tsconv", "projlayer", "convnext",
                                 "convlstm", "tcn", "seanet"])
    parser.add_argument("--vae_dim", type=int, default=1024,
                        help="VAE latent dim (4*H*H): 1024, 4096, or 16384")
    parser.add_argument("--use_visual_channels", action="store_true")
    parser.add_argument("--pretrained_encoder", type=str, default="",
                        help="Path to a pre-trained encoder checkpoint. "
                             "When set, Phase 1 (encoder training) is skipped "
                             "and this checkpoint is used directly for Phase 2 "
                             "(prior training).")

    # Training
    parser.add_argument("--encoder_epochs", type=int, default=500)
    parser.add_argument("--lr_encoder", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--cosine_weight", type=float, default=0.1,
                        help="Weight for cosine similarity loss alongside MSE")
    parser.add_argument("--recon_weight", type=float, default=0.0,
                        help="Weight for pixel reconstruction loss via frozen VAE "
                             "decoder (0=disabled, recommended: 0.5)")
    parser.add_argument("--lpips_weight", type=float, default=0.0,
                        help="Weight for LPIPS perceptual loss via frozen VGG "
                             "(0=disabled, recommended: 0.1)")
    parser.add_argument("--vae_model_path", type=str, default="",
                        help="Path to SDXL model dir for image-space losses "
                             "(required when recon_weight > 0 or lpips_weight > 0)")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=str, default="cuda:0")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
                        help="Gradient accumulation steps. Effective batch = "
                             "batch_size * grad_accum_steps. Use >1 to simulate "
                             "large batches without OOM.")

    # Prior (bridge)
    parser.add_argument("--train_prior", action="store_true", default=True)
    parser.add_argument("--no_prior", dest="train_prior", action="store_false")
    parser.add_argument("--prior_arch", type=str, default="hybrid",
                        choices=["mlp_small", "mlp_wide", "concat", "dit",
                                 "crossattn", "hybrid"])
    parser.add_argument("--prior_epochs", type=int, default=500)
    parser.add_argument("--lr_prior", type=float, default=1e-3)
    parser.add_argument("--prior_batch_size", type=int, default=1024)
    parser.add_argument("--prior_dropout", type=float, default=0.3)
    parser.add_argument("--prior_patience", type=int, default=20)
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--no_ema", dest="use_ema", action="store_false")
    parser.add_argument("--ema_decay", type=float, default=0.999)

    # Bridge hyperparameters
    parser.add_argument("--bridge_interval", type=int, default=1000)
    parser.add_argument("--bridge_beta_max", type=float, default=20.0)
    parser.add_argument("--bridge_ot_ode", action="store_true", default=True)
    parser.add_argument("--no_ot_ode", dest="bridge_ot_ode", action="store_false")
    parser.add_argument("--x1_noise_std", type=float, default=0.0)

    # MixAvgRepetitions
    parser.add_argument("--mix_avg_repetitions", action="store_true", default=True)
    parser.add_argument("--no_mix_avg", dest="mix_avg_repetitions",
                        action="store_false")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")
    sub = args.subject

    timestamp = time.strftime("%m-%d_%H-%M-%S")
    vae_tag = f"vae{args.vae_dim}"
    if args.run_tag:
        results_dir = os.path.join(args.output_dir, args.model_arch, vae_tag,
                                   sub, args.run_tag, timestamp)
    else:
        results_dir = os.path.join(args.output_dir, args.model_arch, vae_tag,
                                   sub, timestamp)
    os.makedirs(results_dir, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  Load data
    # ──────────────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  Low-Level EEG → VAE Regression Training")
    print("=" * 60)
    print(f"  Subject:      {sub}")
    print(f"  Encoder:      {args.model_arch}")
    print(f"  VAE dim:      {args.vae_dim}")
    latent_side = int((args.vae_dim / 4) ** 0.5)
    latent_shape = (4, latent_side, latent_side)
    print(f"  VAE shape:    {latent_shape}")
    print(f"  Prior arch:   {args.prior_arch}" if args.train_prior else "  Prior: none")
    if args.grad_accum_steps > 1:
        eff_bs = args.batch_size * args.grad_accum_steps
        print(f"  Batch size:   {args.batch_size} × {args.grad_accum_steps} accum = {eff_bs} effective")
    else:
        print(f"  Batch size:   {args.batch_size}")
    print(f"  Output:       {results_dir}")
    print("=" * 60)

    num_channels = NUM_VISUAL_CHANNELS if args.use_visual_channels else 63
    channel_indices = VISUAL_CHANNEL_INDICES if args.use_visual_channels else None

    print("\nLoading training dataset...")
    train_dataset = EEGDataset(
        args.data_path, subjects=[sub], train=True,
        mix_avg_repetitions=args.mix_avg_repetitions,
    )
    val_size = max(1, int(len(train_dataset) * args.val_ratio))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    # Load VAE latent targets
    vae_train_path = os.path.join(args.vae_features_dir,
                                   "sdxl_vae_latents_train.pt")
    vae_targets_all = load_vae_features(vae_train_path)
    assert vae_targets_all is not None, f"Cannot load VAE features from {vae_train_path}"
    print(f"  VAE targets: {vae_targets_all.shape}")

    if vae_targets_all.shape[1] != args.vae_dim:
        raise ValueError(
            f"VAE features dim {vae_targets_all.shape[1]} != --vae_dim {args.vae_dim}. "
            f"Re-extract VAE latents at the correct resolution."
        )

    # ──────────────────────────────────────────────────────────────────────────
    #  Phase 1: Encoder training (MSE regression)
    # ──────────────────────────────────────────────────────────────────────────
    encoder_save_path = os.path.join(results_dir, "encoder_best.pth")

    if args.pretrained_encoder:
        print("\n" + "=" * 60)
        print("  Phase 1: SKIPPED (using pre-trained encoder)")
        print(f"  Checkpoint: {args.pretrained_encoder}")
        print("=" * 60)

        encoder_save_path = args.pretrained_encoder
        best_epoch = -1
        best_val_mse = -1.0

    else:
        print("\n" + "=" * 60)
        print("  Phase 1: Encoder Training (MSE → VAE latent)")
        print("=" * 60)

        eeg_model = build_encoder(
            args.model_arch, num_channels=num_channels,
            num_latents=args.vae_dim,
        ).to(device)
        n_params = sum(p.numel() for p in eeg_model.parameters() if p.requires_grad)
        print(f"  Encoder params: {n_params:,}")

        optimizer = torch.optim.AdamW(eeg_model.parameters(), lr=args.lr_encoder,
                                      weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.encoder_epochs, eta_min=1e-6)

        vae_for_loss = None
        lpips_fn = None
        if args.recon_weight > 0 or args.lpips_weight > 0:
            if not args.vae_model_path:
                raise ValueError(
                    "--vae_model_path required when recon_weight > 0 "
                    "or lpips_weight > 0")
            from diffusers import AutoencoderKL
            print(f"  Loading frozen VAE decoder from {args.vae_model_path} ...")
            vae_for_loss = AutoencoderKL.from_pretrained(
                args.vae_model_path, subfolder="vae")
            vae_for_loss.eval().requires_grad_(False)
            vae_for_loss.to(device)
            if args.lpips_weight > 0:
                try:
                    import lpips
                except ImportError:
                    raise ImportError(
                        "lpips package required for perceptual loss: "
                        "pip install lpips")
                lpips_fn = lpips.LPIPS(net='vgg').eval().to(device)
                lpips_fn.requires_grad_(False)
                print("  LPIPS (VGG) loaded")
            print(f"  Image losses: recon_w={args.recon_weight}, "
                  f"lpips_w={args.lpips_weight}")

        best_val_mse = float("inf")
        best_epoch = 0
        patience_counter = 0
        log_path = os.path.join(results_dir, "training_log.csv")

        with open(log_path, "w") as f:
            f.write("epoch,train_loss,val_mse,val_cosine,lr\n")

        for epoch in range(1, args.encoder_epochs + 1):
            train_loss = train_encoder_epoch(
                eeg_model, train_loader, optimizer, device,
                vae_targets_all, channel_indices, args.cosine_weight,
                vae=vae_for_loss, lpips_fn=lpips_fn,
                recon_weight=args.recon_weight, lpips_weight=args.lpips_weight,
                latent_shape=latent_shape,
                grad_accum_steps=args.grad_accum_steps,
            )
            val_mse, val_cos = eval_encoder(
                eeg_model, val_loader, device, vae_targets_all, channel_indices,
            )
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            with open(log_path, "a") as f:
                f.write(f"{epoch},{train_loss:.6f},{val_mse:.6f},{val_cos:.4f},{lr:.2e}\n")

            improved = val_mse < best_val_mse
            if improved:
                best_val_mse = val_mse
                best_epoch = epoch
                patience_counter = 0
                torch.save(eeg_model.state_dict(), encoder_save_path)
            else:
                patience_counter += 1

            if epoch % 10 == 0 or epoch == 1 or improved:
                mark = " *" if improved else ""
                print(f"  [{epoch:4d}/{args.encoder_epochs}] "
                      f"loss={train_loss:.4f}  val_mse={val_mse:.4f}  "
                      f"cos={val_cos:.4f}  lr={lr:.1e}{mark}")

            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch} "
                      f"(best={best_epoch}, val_mse={best_val_mse:.4f})")
                break

        del eeg_model
        if vae_for_loss is not None:
            del vae_for_loss
        if lpips_fn is not None:
            del lpips_fn
        torch.cuda.empty_cache()
        print(f"\n  Best encoder: epoch {best_epoch}, val_mse={best_val_mse:.4f}")
        print(f"  Saved to: {encoder_save_path}")

    # ──────────────────────────────────────────────────────────────────────────
    #  Phase 2: Bridge Prior training
    # ──────────────────────────────────────────────────────────────────────────
    prior_save_path = ""
    if args.train_prior:
        print("\n" + "=" * 60)
        print("  Phase 2: Bridge Prior Training (normalised space)")
        print("=" * 60)

        # Build encoder, load best weights, extract features
        eeg_model = build_encoder(
            args.model_arch, num_channels=num_channels,
            num_latents=args.vae_dim,
        ).to(device)
        eeg_model.load_state_dict(
            torch.load(encoder_save_path, map_location=device, weights_only=False))
        eeg_model.eval()
        print(f"  Loaded encoder from: {encoder_save_path}")

        full_train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                       shuffle=False, num_workers=0)
        eeg_feats, vae_feats = extract_features_ordered(
            eeg_model, full_train_loader, device, channel_indices, vae_targets_all)

        del eeg_model
        torch.cuda.empty_cache()

        print(f"  EEG features: {eeg_feats.shape}")
        print(f"  VAE targets:  {vae_feats.shape}")

        # Compute normalisation stats
        mean_x0 = vae_feats.mean(dim=0)
        std_x0 = vae_feats.std(dim=0).clamp(min=1e-6)
        mean_x1 = eeg_feats.mean(dim=0)
        std_x1 = eeg_feats.std(dim=0).clamp(min=1e-6)

        print(f"  VAE stats: mean_norm={mean_x0.norm():.2f}, "
              f"std_mean={std_x0.mean():.4f}")
        print(f"  EEG stats: mean_norm={mean_x1.norm():.2f}, "
              f"std_mean={std_x1.mean():.4f}")

        # Build bridge prior
        pipe = build_prior(
            "bridge", prior_arch=args.prior_arch,
            use_ema=args.use_ema, ema_decay=args.ema_decay,
            cond_dim=args.vae_dim, embed_dim=args.vae_dim,
            dropout=args.prior_dropout, device=str(device),
            interval=args.bridge_interval,
            beta_max=args.bridge_beta_max,
            ot_ode=args.bridge_ot_ode,
            x1_noise_std=args.x1_noise_std,
        )
        pipe.set_normalization(mean_x0, std_x0, mean_x1, std_x1)

        n_prior_params = sum(p.numel() for p in pipe.diffusion_prior.parameters()
                             if p.requires_grad)
        print(f"  Prior params: {n_prior_params:,}")

        # Prior dataset: h_embeddings = target (VAE latent, x0),
        #                c_embeddings = condition (EEG encoder output, x1)
        prior_full_dataset = EmbeddingDataset(
            c_embeddings=eeg_feats,
            h_embeddings=vae_feats,
        )
        prior_val_size = max(1, int(len(prior_full_dataset) * args.val_ratio))
        prior_train_size = len(prior_full_dataset) - prior_val_size
        prior_train_set, prior_val_set = torch.utils.data.random_split(
            prior_full_dataset, [prior_train_size, prior_val_size],
            generator=torch.Generator().manual_seed(args.seed),
        )
        prior_train_loader = DataLoader(prior_train_set,
                                        batch_size=args.prior_batch_size,
                                        shuffle=True, drop_last=True)
        prior_val_loader = DataLoader(prior_val_set,
                                      batch_size=args.prior_batch_size,
                                      shuffle=False, drop_last=False)
        print(f"  Prior train/val split: {prior_train_size}/{prior_val_size}")

        pipe.setup_optimizer(prior_train_loader, num_epochs=args.prior_epochs,
                             learning_rate=args.lr_prior,
                             grad_accum_steps=args.grad_accum_steps)

        best_prior_val_loss = float("inf")
        best_prior_epoch = 0
        prior_patience_counter = 0
        prior_save_path = os.path.join(results_dir, "prior_best.pth")
        prior_log = os.path.join(results_dir, "prior_log.csv")

        with open(prior_log, "w") as f:
            f.write("epoch,train_loss,val_loss\n")

        prior_accum = args.grad_accum_steps
        if prior_accum > 1:
            print(f"  Prior grad accumulation: {prior_accum} steps "
                  f"(effective bs = {args.prior_batch_size * prior_accum})")

        for epoch in range(1, args.prior_epochs + 1):
            train_loss = pipe.train_one_epoch(prior_train_loader,
                                              grad_accum_steps=prior_accum)
            val_loss = pipe.eval_loss(prior_val_loader)

            with open(prior_log, "a") as f:
                f.write(f"{epoch},{train_loss:.6f},{val_loss:.6f}\n")

            improved = val_loss < best_prior_val_loss
            if improved:
                best_prior_val_loss = val_loss
                best_prior_epoch = epoch
                prior_patience_counter = 0
                save_prior_checkpoint(pipe, prior_save_path)
            else:
                prior_patience_counter += 1

            if epoch % 10 == 0 or epoch == 1 or improved:
                mark = " *" if improved else ""
                print(f"  [{epoch:4d}/{args.prior_epochs}] "
                      f"train={train_loss:.6f}  val={val_loss:.6f}{mark}")

            if prior_patience_counter >= args.prior_patience:
                print(f"  Early stopping at epoch {epoch} "
                      f"(best={best_prior_epoch}, "
                      f"val_loss={best_prior_val_loss:.6f})")
                break

        print(f"\n  Best prior: epoch {best_prior_epoch}, "
              f"val_loss={best_prior_val_loss:.6f}")
        print(f"  Saved to: {prior_save_path}")

    # ──────────────────────────────────────────────────────────────────────────
    #  Write paths_info
    # ──────────────────────────────────────────────────────────────────────────
    info_path = os.path.join(results_dir, "paths_info.txt")
    with open(info_path, "w") as f:
        f.write(f"encoder_path={encoder_save_path}\n")
        f.write(f"prior_path={prior_save_path}\n")
        f.write(f"model_arch={args.model_arch}\n")
        f.write(f"vae_dim={args.vae_dim}\n")
        f.write(f"prior_arch={args.prior_arch}\n")
        f.write(f"subject={sub}\n")
        f.write(f"timestamp={timestamp}\n")
        if args.pretrained_encoder:
            f.write(f"pretrained_encoder={args.pretrained_encoder}\n")
        else:
            f.write(f"best_encoder_epoch={best_epoch}\n")
            f.write(f"best_val_mse={best_val_mse:.6f}\n")
        if args.train_prior:
            f.write(f"best_prior_epoch={best_prior_epoch}\n")
            f.write(f"best_prior_val_loss={best_prior_val_loss:.6f}\n")

    # Write marker file if requested by shell script
    marker_path = os.environ.get("_BHA_PATHS_MARKER", "")
    if marker_path:
        with open(marker_path, "w") as f:
            f.write(info_path)

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Encoder: {encoder_save_path}")
    if prior_save_path:
        print(f"  Prior:   {prior_save_path}")
    print(f"  Info:    {info_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
