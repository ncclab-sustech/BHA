"""Controlled same-concept raw-signal averaging for THINGS-EEG2."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ConceptAverageBatch:
    signals: Tensor
    labels: Tensor
    subject_ids: Tensor
    image_indices: Tensor
    raw_indices: Tensor


class EEGConceptAverageBatcher:
    """Sample subject-pure concept groups while maximizing image diversity.

    THINGS-EEG2 provides ten training images per concept and four repetitions
    per image.  For K<=10, every averaged signal is drawn from a different
    image.  For K>10, all ten images are represented before extra repetitions
    are sampled.  Only indices from the outer training split are eligible.
    """

    def __init__(
        self,
        data: Tensor,
        labels: Tensor,
        subject_ids: Tensor,
        train_indices: list[int],
        *,
        num_classes: int,
        conditions_per_class: int,
        repetitions_per_condition: int,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.labels = torch.as_tensor(labels, dtype=torch.long).cpu()
        self.subject_ids = torch.as_tensor(subject_ids, dtype=torch.long).cpu()
        self.num_classes = int(num_classes)
        self.conditions_per_class = int(conditions_per_class)
        self.repetitions_per_condition = int(repetitions_per_condition)
        self.samples_per_class = (
            self.conditions_per_class * self.repetitions_per_condition
        )
        self.samples_per_subject = self.num_classes * self.samples_per_class
        self.seed = int(seed)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(self.seed)

        groups: dict[int, dict[int, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for index in train_indices:
            index = int(index)
            subject = int(self.subject_ids[index])
            label = int(self.labels[index])
            local_index = index % self.samples_per_subject
            within_class = local_index % self.samples_per_class
            condition = within_class // self.repetitions_per_condition
            group_id = subject * self.num_classes + label
            groups[group_id][condition].append(index)

        if not groups:
            raise ValueError("No EEG concept-average training groups were built")
        self.groups = {
            group_id: {
                condition: tuple(indices)
                for condition, indices in sorted(condition_groups.items())
            }
            for group_id, condition_groups in sorted(groups.items())
        }
        self.group_ids = tuple(self.groups)
        self._group_order = torch.empty(0, dtype=torch.long)
        self._group_cursor = 0
        self._reshuffle_groups()

    def _reshuffle_groups(self) -> None:
        order = torch.randperm(len(self.group_ids), generator=self.generator)
        self._group_order = order
        self._group_cursor = 0

    def _next_groups(self, count: int) -> list[int]:
        if count <= 1 or count > len(self.group_ids):
            raise ValueError(
                f"classes_per_batch must be in [2,{len(self.group_ids)}], got {count}"
            )
        selected: list[int] = []
        while len(selected) < count:
            remaining = len(self.group_ids) - self._group_cursor
            take = min(count - len(selected), remaining)
            positions = self._group_order[
                self._group_cursor : self._group_cursor + take
            ].tolist()
            selected.extend(self.group_ids[position] for position in positions)
            self._group_cursor += take
            if self._group_cursor == len(self.group_ids):
                self._reshuffle_groups()
        if len(set(selected)) != len(selected):
            # This is possible only when a request wraps the epoch boundary.
            # Resample a fresh permutation so contrastive groups remain unique.
            self._reshuffle_groups()
            positions = self._group_order[:count].tolist()
            selected = [self.group_ids[position] for position in positions]
            self._group_cursor = count
        return selected

    def sample(self, *, examples_per_concept: int, classes_per_batch: int) -> ConceptAverageBatch:
        k = int(examples_per_concept)
        group_ids = self._next_groups(int(classes_per_batch))
        averaged_signals: list[Tensor] = []
        semantic_labels: list[int] = []
        subjects: list[int] = []
        image_rows: list[list[int]] = []
        raw_rows: list[list[int]] = []

        for group_id in group_ids:
            condition_groups = self.groups[group_id]
            all_indices = [
                index
                for indices in condition_groups.values()
                for index in indices
            ]
            if k <= 0 or k > len(all_indices):
                raise ValueError(
                    f"examples_per_concept must be in [1,{len(all_indices)}], got {k}"
                )

            conditions = list(condition_groups)
            order = torch.randperm(
                len(conditions), generator=self.generator
            ).tolist()
            selected: list[int] = []
            for position in order[: min(k, len(conditions))]:
                candidates = condition_groups[conditions[position]]
                choice = int(torch.randint(
                    len(candidates), (1,), generator=self.generator
                ).item())
                selected.append(candidates[choice])

            if len(selected) < k:
                remaining = [index for index in all_indices if index not in selected]
                extra_order = torch.randperm(
                    len(remaining), generator=self.generator
                )[: k - len(selected)]
                selected.extend(remaining[position] for position in extra_order.tolist())

            selected_tensor = torch.tensor(selected, dtype=torch.long)
            averaged_signals.append(
                self.data.index_select(0, selected_tensor).float().mean(dim=0)
            )
            label = int(self.labels[selected[0]])
            subject = int(self.subject_ids[selected[0]])
            semantic_labels.append(label)
            subjects.append(subject)
            raw_rows.append(selected)
            image_rows.append([
                label * self.conditions_per_class
                + (
                    (index % self.samples_per_subject) % self.samples_per_class
                ) // self.repetitions_per_condition
                for index in selected
            ])

        return ConceptAverageBatch(
            signals=torch.stack(averaged_signals),
            labels=torch.tensor(semantic_labels, dtype=torch.long),
            subject_ids=torch.tensor(subjects, dtype=torch.long),
            image_indices=torch.tensor(image_rows, dtype=torch.long),
            raw_indices=torch.tensor(raw_rows, dtype=torch.long),
        )
