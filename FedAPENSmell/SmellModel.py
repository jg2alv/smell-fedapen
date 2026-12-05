"""Private image encoder and SMELL prototypes for same/different class pairs."""

import torch
from torch import nn


class PairPrototypeLoss(nn.Module):
    def __init__(self, embedding_size=64, similar_prototypes=2, dissimilar_prototypes=2):
        super().__init__()
        self.similar_prototypes = nn.Parameter(torch.cat([
            torch.zeros(1, embedding_size),
            torch.randn(similar_prototypes - 1, embedding_size),
        ]))
        self.dissimilar_prototypes = nn.Parameter(
            torch.randn(dissimilar_prototypes, embedding_size) + 2.0
        )

    def forward(self, first, second, labels):
        differences = torch.abs(first - second).unsqueeze(1)
        similar_distances = (differences - self.similar_prototypes).square().sum(dim=2)
        dissimilar_distances = (differences - self.dissimilar_prototypes).square().sum(dim=2)
        # Log-space form of the original 1 / (1 + distance**2) probabilities.
        similar_scores = -torch.log1p(similar_distances)
        dissimilar_scores = -torch.log1p(dissimilar_distances)
        denominator = torch.logsumexp(torch.cat([similar_scores, dissimilar_scores], dim=1), dim=1)
        log_similar = torch.logsumexp(similar_scores, dim=1) - denominator
        log_dissimilar = torch.logsumexp(dissimilar_scores, dim=1) - denominator
        return -torch.where(labels.bool(), log_similar, log_dissimilar).mean()


class PrivateSmellModel(nn.Module):
    def __init__(self, encoder, embedding_size=64):
        super().__init__()
        self.encoder = encoder
        self.pair_loss = PairPrototypeLoss(embedding_size)

    def forward(self, images):
        return self.encoder(images)
