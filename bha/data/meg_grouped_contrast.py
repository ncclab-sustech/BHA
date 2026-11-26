"""Class-grouped batching and multi-positive CLIP loss for THINGS-MEG.

THINGS-MEG training contains 12 distinct images for each object concept, while
the standard 200-way test averages the 12 MEG responses within a concept.  A
one-positive InfoNCE batch incorrectly treats other images from the same
concept as negatives.  This module makes the training objective match the
evaluation unit without using any validation or test labels.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence

import torch
from torch import Tensor
from torch.utils.data import Sampler

from bha.data import nsd as _nsd_mode


def grouped_mean(
    values: Tensor, labels: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Average rows by label while preserving a deterministic sorted order."""

    if values.ndim < 2:
        raise ValueError("values must have a batch and at least one feature axis")
    labels = labels.to(device=values.device, dtype=torch.long)
    if labels.ndim != 1 or labels.numel() != values.shape[0]:
        raise ValueError("labels must contain one entry per value row")
    unique, inverse = torch.unique(labels, sorted=True, return_inverse=True)
    counts = torch.bincount(inverse, minlength=unique.numel()).to(values.dtype)
    means = values.new_zeros((unique.numel(), *values.shape[1:]))
    means.index_add_(0, inverse, values)
    means = means / counts.view(-1, *([1] * (values.ndim - 1)))
    return means, unique, inverse, counts


def subject_class_group_ids(
    class_labels: Tensor, subject_ids: Tensor
) -> Tensor:
    """Encode a collision-free ``(subject, class)`` grouping key.

    Signal-domain averaging must never combine MEG from different people.
    The semantic class label remains separate and is still used by the
    multi-positive contrastive objective after each subject-class group has
    been averaged.
    """

    class_labels = torch.as_tensor(class_labels, dtype=torch.long)
    subject_ids = torch.as_tensor(
        subject_ids, dtype=torch.long, device=class_labels.device
    )
    if class_labels.ndim != 1 or subject_ids.shape != class_labels.shape:
        raise ValueError("class_labels and subject_ids must be matching 1-D tensors")
    if class_labels.numel() == 0:
        raise ValueError("class_labels must be non-empty")
    if torch.any(class_labels < 0) or torch.any(subject_ids < 0):
        raise ValueError("class_labels and subject_ids must be non-negative")
    class_stride = int(class_labels.max().item()) + 1
    return subject_ids * class_stride + class_labels


def first_k_per_group_mask(group_ids: Tensor, k: int) -> Tensor:
    """Select exactly the first K rows of every group in batch order."""

    group_ids = torch.as_tensor(group_ids, dtype=torch.long)
    if _nsd_mode.is_nsd() and group_ids.device.type != "cpu":
        # --dataset nsd (speed only): run the identical row loop on CPU instead of
        # issuing one device sync per row; the returned mask is the same.
        return first_k_per_group_mask(group_ids.cpu(), k).to(group_ids.device)
    if group_ids.ndim != 1 or group_ids.numel() == 0:
        raise ValueError("group_ids must be a non-empty 1-D tensor")
    k = int(k)
    if k <= 0:
        raise ValueError("k must be positive")
    _, inverse, counts = torch.unique(
        group_ids, sorted=True, return_inverse=True, return_counts=True
    )
    if torch.any(counts < k):
        raise ValueError(
            f"Every group must contain at least {k} rows; min={int(counts.min())}"
        )
    selected = torch.zeros_like(group_ids, dtype=torch.bool)
    seen = torch.zeros(counts.numel(), dtype=torch.long, device=group_ids.device)
    for row, group_index in enumerate(inverse):
        group = int(group_index)
        if seen[group] < k:
            selected[row] = True
            seen[group] += 1
    return selected


class ClassGroupedBatchSampler(Sampler[list[int]]):
    """Yield batches containing K examples from each of R distinct classes.

    Indices yielded by this sampler are local to the supplied training subset.
    Every class is visited in several shuffled rounds so, for the standard
    12-image THINGS-MEG class and K=4, all images are consumed once before the
    class is reused.  The final incomplete R-class batch in each round is
    dropped to keep contrastive batch size constant.
    """

    def __init__(
        self,
        labels: Sequence[int] | Tensor,
        *,
        examples_per_class: int = 4,
        classes_per_batch: int = 64,
        seed: int = 42,
        rounds_per_epoch: int = 0,
        round_stride: int = 0,
    ) -> None:
        labels = torch.as_tensor(labels, dtype=torch.long).cpu()
        if labels.ndim != 1 or labels.numel() == 0:
            raise ValueError("labels must be a non-empty 1-D sequence")
        self.examples_per_class = int(examples_per_class)
        self.classes_per_batch = int(classes_per_batch)
        self.seed = int(seed)
        self.round_stride = (
            int(round_stride) if int(round_stride) > 0
            else self.examples_per_class
        )
        if self.examples_per_class <= 0 or self.classes_per_batch <= 1:
            raise ValueError(
                "examples_per_class must be positive and classes_per_batch > 1"
            )
        grouped: dict[int, list[int]] = defaultdict(list)
        for local_index, label in enumerate(labels.tolist()):
            grouped[int(label)].append(local_index)
        if len(grouped) < self.classes_per_batch:
            raise ValueError(
                f"Need at least {self.classes_per_batch} classes, found {len(grouped)}"
            )
        too_small = {
            label: len(indices)
            for label, indices in grouped.items()
            if len(indices) < self.examples_per_class
        }
        # --dataset nsd: a "class" is one NSD image with up to 3 single trials.
        # Images of the incomplete subjects (S3/4/6/8) may have 1-2 observed
        # trials; __iter__ already cycles indices modulo the group size, so
        # such groups fill their K slots by repeating observed trials.
        if too_small and not _nsd_mode.is_nsd():
            raise ValueError(
                "Every class must contain at least K examples; smallest failures: "
                f"{dict(list(too_small.items())[:5])}"
            )
        self.groups = {label: tuple(indices) for label, indices in grouped.items()}
        self.class_ids = tuple(sorted(self.groups))
        natural_rounds = max(
            math.ceil(len(indices) / self.examples_per_class)
            for indices in self.groups.values()
        )
        self.rounds = (
            int(rounds_per_epoch) if int(rounds_per_epoch) > 0 else natural_rounds
        )
        self.batches_per_round = len(self.class_ids) // self.classes_per_batch
        self.epoch = 0

    @property
    def batch_size(self) -> int:
        return self.examples_per_class * self.classes_per_batch

    def __len__(self) -> int:
        return self.rounds * self.batches_per_round

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        shuffled: dict[int, Tensor] = {}
        for class_id, indices in self.groups.items():
            values = torch.tensor(indices, dtype=torch.long)
            order = torch.randperm(values.numel(), generator=generator)
            shuffled[class_id] = values.index_select(0, order)

        class_tensor = torch.tensor(self.class_ids, dtype=torch.long)
        for round_index in range(self.rounds):
            order = torch.randperm(class_tensor.numel(), generator=generator)
            round_classes = class_tensor.index_select(0, order)
            usable = self.batches_per_round * self.classes_per_batch
            round_classes = round_classes[:usable]
            for start in range(0, usable, self.classes_per_batch):
                batch: list[int] = []
                for class_id_tensor in round_classes[
                    start : start + self.classes_per_batch
                ]:
                    class_id = int(class_id_tensor)
                    indices = shuffled[class_id]
                    # An explicit stride lets a larger auxiliary-average K
                    # coexist with a fixed K=4 main branch: the first four
                    # returned rows rotate through all 12 observations over
                    # three rounds, even when examples_per_class is 6/8/12.
                    offset = round_index * self.round_stride
                    selection = torch.arange(
                        offset,
                        offset + self.examples_per_class,
                        dtype=torch.long,
                    ) % indices.numel()
                    batch.extend(indices.index_select(0, selection).tolist())
                yield batch


def multipositive_symmetric_clip_loss(
    query_features: Tensor,
    target_features: Tensor,
    labels: Tensor,
    logit_scale: Tensor,
    *,
    positive_mode: str = "logsumexp",
) -> Tensor:
    """Symmetric InfoNCE with every same-class pair marked positive.

    ``logsumexp`` treats any same-class target as sufficient evidence and is
    robust to large visual variation within an object concept. ``mean_logprob``
    is the supervised-contrastive form and explicitly pulls a query toward all
    same-class images.
    """

    if query_features.ndim != 2 or target_features.ndim != 2:
        raise ValueError("query_features and target_features must be [B,D]")
    if query_features.shape != target_features.shape:
        raise ValueError(
            "query and target shapes must match, got "
            f"{tuple(query_features.shape)} and {tuple(target_features.shape)}"
        )
    labels = labels.to(device=query_features.device, dtype=torch.long)
    if labels.ndim != 1 or labels.numel() != query_features.shape[0]:
        raise ValueError("labels must contain one entry per feature row")
    query = torch.nn.functional.normalize(query_features, dim=-1)
    target = torch.nn.functional.normalize(target_features, dim=-1)
    logits = logit_scale * query @ target.transpose(0, 1)
    positives = labels[:, None].eq(labels[None, :])
    negative_infinity = torch.finfo(logits.dtype).min

    positive_mode = str(positive_mode).strip().lower()
    if positive_mode not in {"logsumexp", "mean_logprob"}:
        raise ValueError(
            "positive_mode must be 'logsumexp' or 'mean_logprob', got "
            f"{positive_mode!r}"
        )

    def direction(values: Tensor, positive_mask: Tensor) -> Tensor:
        denominator = torch.logsumexp(values, dim=-1)
        if positive_mode == "logsumexp":
            positive_logits = values.masked_fill(
                ~positive_mask, negative_infinity
            )
            numerator = torch.logsumexp(positive_logits, dim=-1)
        else:
            positive_count = positive_mask.sum(dim=-1).clamp_min(1)
            numerator = (
                values.masked_fill(~positive_mask, 0.0).sum(dim=-1)
                / positive_count
            )
        return (denominator - numerator).mean()

    return 0.5 * (
        direction(logits, positives)
        + direction(logits.transpose(0, 1), positives.transpose(0, 1))
    )


def grouped_prototype_clip_loss(
    query_features: Tensor,
    target_features: Tensor,
    labels: Tensor,
    logit_scale: Tensor,
) -> Tensor:
    """Contrast every example against within-batch class prototypes."""

    labels = labels.to(device=query_features.device, dtype=torch.long)
    unique, inverse = torch.unique(labels, sorted=True, return_inverse=True)
    if unique.numel() < 2:
        raise ValueError("Prototype CLIP requires at least two classes")
    query = torch.nn.functional.normalize(query_features, dim=-1)
    target = torch.nn.functional.normalize(target_features, dim=-1)
    counts = torch.bincount(inverse, minlength=unique.numel()).to(query.dtype)
    query_prototypes = query.new_zeros(unique.numel(), query.shape[-1])
    target_prototypes = target.new_zeros(unique.numel(), target.shape[-1])
    query_prototypes.index_add_(0, inverse, query)
    target_prototypes.index_add_(0, inverse, target)
    query_prototypes = torch.nn.functional.normalize(
        query_prototypes / counts[:, None], dim=-1
    )
    target_prototypes = torch.nn.functional.normalize(
        target_prototypes / counts[:, None], dim=-1
    )
    query_logits = logit_scale * query @ target_prototypes.transpose(0, 1)
    target_logits = logit_scale * target @ query_prototypes.transpose(0, 1)
    return 0.5 * (
        torch.nn.functional.cross_entropy(query_logits, inverse)
        + torch.nn.functional.cross_entropy(target_logits, inverse)
    )


__all__ = [
    "ClassGroupedBatchSampler",
    "grouped_mean",
    "grouped_prototype_clip_loss",
    "multipositive_symmetric_clip_loss",
    "first_k_per_group_mask",
    "subject_class_group_ids",
]
