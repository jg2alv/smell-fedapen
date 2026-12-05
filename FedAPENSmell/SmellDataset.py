"""Balanced pair sampling from each client's training partition."""

import random

from torch.utils.data import Dataset


class PairDataset(Dataset):
    def __init__(self, partition, num_pairs, seed, *, transform):
        self.partition = partition.with_transform(transform)
        self.num_pairs = num_pairs
        self.seed = seed
        self.epoch = 0
        self.indices = {}
        for index, label in enumerate(partition["label"]):
            self.indices.setdefault(label, []).append(index)
        self.labels = tuple(self.indices)
        self.positive_labels = tuple(label for label, indices in self.indices.items() if len(indices) >= 2)

    @property
    def has_both_pair_types(self):
        return len(self.labels) >= 2 and bool(self.positive_labels)

    def __len__(self):
        return self.num_pairs

    def __getitem__(self, index):
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}")
        similar = index % 2 == 0
        if similar:
            label = rng.choice(self.positive_labels)
            first, second = rng.sample(self.indices[label], 2)
        else:
            first_label, second_label = rng.sample(self.labels, 2)
            first = rng.choice(self.indices[first_label])
            second = rng.choice(self.indices[second_label])
        return {
            "first": self.partition[first]["image"],
            "second": self.partition[second]["image"],
            "similar": int(similar),
        }
