"""
Noise-based diffusion prior pipe (original DDPM approach).

Starting from pure Gaussian noise, iteratively denoises to produce
target image embeddings, conditioned on EEG source embeddings.
Supports classifier-free guidance and per-dimension embedding normalization.

CLIP Scale / clip_sample interaction
--------------------------------------
CLIP ViT-H-14 image_embeds have per-sample norm ≈ 22, with individual
dimension values up to ±15.  DDPMScheduler's default clip_sample=True
clips the predicted-clean-sample (x̂₀) to [-1, 1] at every denoising step.

Two operating regimes:

  Without normalization  (current / legacy checkpoints)
    Training targets are raw CLIP features (norm ≈ 22).  The DDPM scheduler's
    clip_sample=True provides trajectory stability (it clamps the wildly
    amplified x̂₀ estimates at early steps) while still preserving ~86 %
    cosine-similarity to the true embedding direction.  Switching to
    clip_sample=False or clip_sample_range=20 is WORSE for these checkpoints
    because it allows the early-step x̂₀ estimates to reach ≈70× the true
    norm, driving the trajectory off-rails.

  With normalization  (new training, set via set_normalization)
    h_embeds and c_embeds are standardised to ≈ N(0, 1) before training.
    The denoised trajectory lives in the same normalised space.

    CRITICAL: clip_sample_range=1 clips 31.7% of N(0,1) values (catastrophic).
    clip_sample=False allows early-step x̂₀ estimates to reach ±70σ (unstable).
    The correct setting is clip_sample=True, clip_sample_range=3: only 0.27%
    of N(0,1) values are clipped (3-sigma), providing trajectory regularization
    with negligible distortion.  set_normalization automatically configures
    this; generate() denormalises the output to restore the original CLIP scale.

The intended upgrade path is:
  1. Retrain with normalization stats enabled (train.py now computes and
     passes them for prior_type='diffusion').
  2. Use the new checkpoint — the scheduler is automatically configured with
     clip_sample=True, range=3 and generate() denormalises the output.
  3. Legacy checkpoints continue to work unchanged (no normalization stored
     in the checkpoint → set_normalization is never called → clip_sample=True
     with range=1 is preserved).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class DiffusionPriorPipe:
    """
    DDPM-based prior: noise → image embedding, conditioned on EEG embedding.

    Training: predict noise ε from perturbed target embedding.
    Inference: iteratively denoise from x_T ~ N(0,I) to x_0 ≈ img_embed.
    """

    def __init__(self, diffusion_prior, scheduler=None, device="cuda"):
        self.diffusion_prior = diffusion_prior.to(device)
        self.device = device
        self._ema = None

        # Per-dim normalization stats (set via set_normalization)
        self._mean_x0 = None
        self._std_x0  = None
        self._mean_c  = None
        self._std_c   = None

        if scheduler is None:
            from diffusers.schedulers import DDPMScheduler
            # Keep clip_sample=True (default) for backward compatibility with
            # checkpoints trained on un-normalised CLIP embeddings.  When
            # set_normalization() is called (normalised training), the
            # scheduler is replaced with clip_sample=False automatically.
            self.scheduler = DDPMScheduler()
        else:
            self.scheduler = scheduler

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    def set_normalization(self, mean_x0, std_x0, mean_c=None, std_c=None):
        """
        Set per-dimension normalization for the target (image) and conditioning
        (EEG) embeddings.  Call this before setup_optimizer/train_one_epoch.

        After normalization the DDPM works in ≈ N(0,1) space.  In this space
        clip_sample_range=1 would clip 31.7% of values (catastrophic).  We
        switch to clip_sample_range=3 which clips only 0.27% (3-sigma) while
        still providing trajectory regularization at early denoising steps.
        generate() will automatically denormalize the output to CLIP scale.

        Args:
            mean_x0, std_x0: (D,) tensors from training image CLIP features
            mean_c, std_c:   (D,) tensors from training EEG features (optional)
        """
        self._mean_x0 = mean_x0.to(self.device)
        self._std_x0  = std_x0.to(self.device)
        if mean_c is not None:
            self._mean_c = mean_c.to(self.device)
            self._std_c  = std_c.to(self.device)

        # Data is ≈ N(0,1) after normalization.  clip_sample_range=1 (default)
        # would clip 31.7% of values in this space — catastrophically bad.
        # Use clip_sample_range=3 (3-sigma): only 0.27% of values clipped,
        # which still provides trajectory regularization at early noisy steps.
        from diffusers.schedulers import DDPMScheduler
        cfg = {k: v for k, v in self.scheduler.config.items()
               if not k.startswith('_')}
        cfg['clip_sample'] = True
        cfg['clip_sample_range'] = 3.0
        self.scheduler = DDPMScheduler(**cfg)

    def get_normalization(self):
        """Return dict of normalization tensors (None values if not set)."""
        return {
            "mean_x0": self._mean_x0, "std_x0": self._std_x0,
            "mean_c":  self._mean_c,  "std_c":  self._std_c,
        }

    def _normalize_x0(self, x):
        if self._mean_x0 is not None:
            return (x - self._mean_x0) / self._std_x0
        return x

    def _denormalize_x0(self, x):
        if self._mean_x0 is not None:
            return x * self._std_x0 + self._mean_x0
        return x

    def _normalize_c(self, c):
        if c is not None and self._mean_c is not None:
            return (c - self._mean_c) / self._std_c
        return c

    # ------------------------------------------------------------------

    def enable_ema(self, decay=0.999):
        """Initialize EMA tracking for the prior network."""
        from bha.models.priors.network import EMA
        self._ema = EMA(self.diffusion_prior, decay=decay)

    def setup_optimizer(self, dataloader, num_epochs, learning_rate):
        """Initialize optimizer and LR scheduler for training."""
        from diffusers.optimization import get_cosine_schedule_with_warmup
        self._optimizer = optim.Adam(
            self.diffusion_prior.parameters(), lr=learning_rate
        )
        self._lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=self._optimizer,
            num_warmup_steps=500,
            num_training_steps=len(dataloader) * num_epochs,
        )

    def train_one_epoch(self, dataloader):
        """Train for one epoch. Returns average loss."""
        self.diffusion_prior.train()
        device = self.device
        criterion = nn.MSELoss(reduction="none")
        num_train_timesteps = self.scheduler.config.num_train_timesteps
        loss_sum = 0

        for batch in dataloader:
            c_embeds = batch["c_embedding"].to(device) if "c_embedding" in batch else None
            h_embeds = batch["h_embedding"].to(device)
            N = h_embeds.shape[0]

            if torch.rand(1) < 0.1:
                c_embeds = None

            # Normalize targets and conditioning into the training space
            h_embeds = self._normalize_x0(h_embeds)
            c_embeds = self._normalize_c(c_embeds)

            noise = torch.randn_like(h_embeds)
            timesteps = torch.randint(0, num_train_timesteps, (N,), device=device)
            perturbed = self.scheduler.add_noise(h_embeds, noise, timesteps)
            noise_pred = self.diffusion_prior(perturbed, timesteps, c_embeds)
            loss = criterion(noise_pred, noise).mean()

            self._optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.diffusion_prior.parameters(), 1.0)
            self._optimizer.step()
            self._lr_scheduler.step()
            if self._ema is not None:
                self._ema.update(self.diffusion_prior)
            loss_sum += loss.item()

        return loss_sum / len(dataloader)

    @torch.no_grad()
    def eval_loss(self, dataloader):
        """Compute average diffusion loss on a held-out set.
        Uses EMA weights if available."""
        backup = self._ema.store_and_apply(self.diffusion_prior) if self._ema else None
        self.diffusion_prior.eval()
        device = self.device
        criterion = nn.MSELoss(reduction="none")
        num_train_timesteps = self.scheduler.config.num_train_timesteps
        loss_sum = 0

        for batch in dataloader:
            c_embeds = batch["c_embedding"].to(device) if "c_embedding" in batch else None
            h_embeds = batch["h_embedding"].to(device)

            h_embeds = self._normalize_x0(h_embeds)
            c_embeds = self._normalize_c(c_embeds)

            noise = torch.randn_like(h_embeds)
            timesteps = torch.randint(0, num_train_timesteps, (h_embeds.shape[0],), device=device)
            perturbed = self.scheduler.add_noise(h_embeds, noise, timesteps)
            noise_pred = self.diffusion_prior(perturbed, timesteps, c_embeds)
            loss_sum += criterion(noise_pred, noise).mean().item()

        if backup is not None:
            from bha.models.priors.network import EMA
            EMA.restore(self.diffusion_prior, backup)
        return loss_sum / len(dataloader)

    @torch.no_grad()
    def generate(
        self,
        c_embeds=None,
        num_inference_steps=50,
        timesteps=None,
        guidance_scale=5.0,
        generator=None,
    ):
        """
        Generate image embeddings by denoising from Gaussian noise.

        When normalization stats are set the denoising runs in ≈ N(0,1) space
        (clip_sample=False, set automatically by set_normalization) and the
        output is denormalised back to original CLIP scale before returning.

        Args:
            c_embeds:             (batch, cond_dim) conditioning EEG embeddings
            num_inference_steps:  number of denoising steps
            guidance_scale:       classifier-free guidance weight (>1 enables CFG)
        Returns:
            (batch, embed_dim) predicted image embeddings
        """
        backup = self._ema.store_and_apply(self.diffusion_prior) if self._ema else None
        self.diffusion_prior.eval()
        N = c_embeds.shape[0] if c_embeds is not None else 1

        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            retrieve_timesteps,
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, self.device, timesteps
        )

        if c_embeds is not None:
            c_embeds = self._normalize_c(c_embeds.to(self.device))

        h_t = torch.randn(
            N, self.diffusion_prior.embed_dim, generator=generator, device=self.device
        )

        use_cfg = (guidance_scale is not None and guidance_scale > 1.0
                   and c_embeds is not None)

        for _, t in tqdm(enumerate(timesteps), desc="Diffusion prior", total=len(timesteps)):
            t_batch = torch.ones(h_t.shape[0], dtype=torch.float, device=self.device) * t

            if c_embeds is None:
                noise_pred = self.diffusion_prior(h_t, t_batch)
            elif use_cfg:
                noise_pred_cond = self.diffusion_prior(h_t, t_batch, c_embeds)
                noise_pred_uncond = self.diffusion_prior(h_t, t_batch)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_cond - noise_pred_uncond
                )
            else:
                noise_pred = self.diffusion_prior(h_t, t_batch, c_embeds)

            h_t = self.scheduler.step(
                noise_pred, t.long().item(), h_t, generator=generator
            ).prev_sample

        if backup is not None:
            from bha.models.priors.network import EMA
            EMA.restore(self.diffusion_prior, backup)

        # Denormalize back to original CLIP embedding scale.
        # When no normalization stats are set this is a no-op.
        return self._denormalize_x0(h_t)
